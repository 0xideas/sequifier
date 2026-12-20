"""Opt-in spawned simulators with explicit requests, deadlines and bounded cleanup."""

import multiprocessing
import pickle
import threading
import time
import traceback
from contextlib import contextmanager
from multiprocessing.reduction import ForkingPickler
from queue import Empty, SimpleQueue

from sequifier.io.memory_budget import resident_bytes
from sequifier.rl.environment import (
    adapter_identity,
    load_online_adapter,
    require_group_start,
)
from sequifier.runtime.resource_accounting import allocation


def require_parallel_group_start(adapter):
    require_group_start(adapter)
    try:
        supported = adapter.supports_parallel_group_start
    except AttributeError:
        supported = False
    if supported is not True:
        raise ValueError(
            "parallel GRPO requires adapter.supports_parallel_group_start = True; "
            "its portable group-start tokens must work in independent adapter instances"
        )


def _serve(connection, spec, threads, mode):
    adapter = None
    request = 0
    try:
        import torch

        torch.set_num_threads(threads)
        adapter = load_online_adapter(spec)
        if mode == "grpo":
            require_parallel_group_start(adapter)
            operations = {"reset_group": adapter.reset_group, "step": adapter.step}
        else:
            operations = {"reset": adapter.reset, "step": adapter.step}
            if adapter.capabilities.exact_snapshot:
                operations.update(
                    snapshot_state=adapter.snapshot_state,
                    restore_state=adapter.restore_state,
                )
        connection.send((request, True, adapter_identity(adapter)))
        while True:
            request, method, args = connection.recv()
            if method not in operations:
                raise ValueError(f"unsupported simulator operation: {method}")
            connection.send((request, True, operations[method](*args)))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        try:
            connection.send((request, False, traceback.format_exc()[-32768:]))
        except (OSError, EOFError):
            pass
    finally:
        try:
            if adapter is not None:
                adapter.close()
        finally:
            connection.close()


def _read_response(connection):
    payload = connection.recv_bytes()
    return len(payload), pickle.loads(payload)


def _pipe_io(tasks):
    while (task := tasks.get()) is not None:
        operation, args, deadline, reply = task
        if time.monotonic() < deadline:
            try:
                response = (True, operation(*args))
            except BaseException as exc:
                response = (False, exc)
            if time.monotonic() < deadline:
                reply.put(response)
            del response
        # Release large messages before waiting for the next operation.
        del task, operation, args, reply


class SimulatorWorkers:
    """One in-flight request per worker; never retries an issued environment action."""

    def __init__(
        self, spec, count, timeout, threads, expected_identity, *, mode="grpo"
    ):
        self.timeout = timeout
        self.connections, self.processes = [], []
        self.pending, self.sequence = {}, 0
        self.requests = {}
        self.closed = False
        self.io_tasks = SimpleQueue()
        self.io_thread = threading.Thread(
            target=_pipe_io, args=(self.io_tasks,), name="simulator-io", daemon=True
        )
        try:
            self.io_thread.start()
            context = multiprocessing.get_context("spawn")
            for index in range(count):
                parent, child = context.Pipe()
                process = context.Process(
                    target=_serve,
                    args=(child, spec, threads, mode),
                    name=f"sequifier-{mode}-simulator-{index}",
                )
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    child.close()
                    raise
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
                self.pending[index] = (0, "startup", time.monotonic() + timeout)
            for index in range(count):
                if self.receive(index) != expected_identity:
                    raise ValueError(
                        f"simulator {index} adapter identity differs from parent"
                    )
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return len(self.connections)

    def _communicate(self, index, operation, *args):
        # Pipe readability only guarantees part of a message. Bound the complete
        # operation without interfering with the evaluation timer on the caller.
        _, method, deadline = self.pending[index]
        reply = SimpleQueue()
        self.io_tasks.put((operation, args, deadline, reply))
        try:
            ok, result = reply.get(timeout=max(0.0, deadline - time.monotonic()))
        except Empty:
            raise TimeoutError(f"simulator {index} timed out during {method}") from None
        if not ok:
            raise result
        return result

    def send(self, index, method, *args):
        if self.closed or index in self.pending:
            raise RuntimeError(
                "simulator is closed or already has an in-flight request"
            )
        if method not in {
            "reset_group",
            "step",
            "reset",
            "snapshot_state",
            "restore_state",
        }:
            raise ValueError(f"unsupported simulator operation: {method}")
        self.sequence += 1
        self.pending[index] = (self.sequence, method, time.monotonic() + self.timeout)
        try:
            payload = ForkingPickler.dumps((self.sequence, method, args))
            storage = self.requests[index] = allocation("worker_payloads")
            storage.resize(len(payload))
            self._communicate(index, self.connections[index].send_bytes, payload)
        except TimeoutError:
            # The evaluation deadline can interrupt any pipe operation.
            raise
        except (OSError, EOFError) as exc:
            raise RuntimeError(
                f"simulator {index} failed while sending {method}"
            ) from exc

    def receive(self, index):
        with self.response(index) as result:
            return result

    @contextmanager
    def response(self, index):
        if self.closed or index not in self.pending:
            raise RuntimeError("simulator has no pending response")
        request, method, _ = self.pending[index]
        with allocation("worker_payloads") as storage:
            try:
                size, (received, ok, result) = self._communicate(
                    index, _read_response, self.connections[index]
                )
                storage.resize(size)
            except TimeoutError:
                raise
            except (OSError, EOFError) as exc:
                raise RuntimeError(f"simulator {index} exited during {method}") from exc
            if received != request:
                raise RuntimeError(
                    f"simulator {index} returned an out-of-order response"
                )
            del self.pending[index]
            request_storage = self.requests.pop(index, None)
            if request_storage is not None:
                request_storage.close()
            if not ok:
                raise RuntimeError(
                    f"simulator {index} failed during {method}:\n{result}"
                )
            if storage.accounting is not None:
                decoded_size = resident_bytes(result)
                storage.resize(size + decoded_size)
                storage.resize(decoded_size)
            yield result

    def close(self):
        if self.closed:
            return
        self.closed = True
        # A timed-out I/O call can still be waiting on a worker until it exits.
        self.io_tasks.put(None)
        # Idle workers close on EOF. Pending workers may still be in a pipe
        # operation, so terminate them before closing their descriptors.
        for index, connection in enumerate(self.connections):
            if index not in self.pending:
                connection.close()
        deadline = time.monotonic() + 2.0
        for process in self.processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic() + 2.0
        for process in self.processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.kill()
        for process in self.processes:
            process.join(timeout=0.1)
        for connection in self.connections:
            connection.close()
        if self.io_thread.ident is not None:
            self.io_thread.join(timeout=0.1)
        self.pending.clear()
        for storage in self.requests.values():
            storage.close()
        self.requests.clear()
