# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-role copies of process-wide inference state.

Some inference state lives at class or module level: symmetric-memory buffers, the MoE
dispatchers' step metadata, the CUDA graph memory pool and capture record, and more.
Every model of a process shares it, which is right while a process serves one model
at a time. Co-resident serving runs a prefill model and a decode model in one process,
on two threads whose forwards overlap, so each needs its own copy.

A thread selects its role once with `set_inference_role` (or temporarily with
`inference_role`). Classes built with `RoleScopedMeta` keep the attributes they list in
`_role_scoped` once per role: while a thread has a role, reading or assigning such an
attribute on the class uses that role's copy, which starts from the value the class
declares. A thread without a role (the default) uses the class attribute itself, so
single-role processes behave exactly as without this module.
"""

import copy
import threading
import weakref
from contextlib import contextmanager
from typing import Any, Callable, Dict, Hashable, Iterator, Optional, Tuple


class _ThreadRole(threading.local):
    role: Optional[Hashable] = None


_thread = _ThreadRole()


def get_inference_role() -> Optional[Hashable]:
    """The calling thread's inference role, or None for the process-wide state."""
    return _thread.role


def set_inference_role(role: Optional[Hashable]) -> None:
    """Select the calling thread's inference role (None selects the process-wide state)."""
    _thread.role = role


def role_thread_context() -> Optional[Callable[[], None]]:
    """What a thread started now needs to run the calling thread's role, or None without one.

    The returned function, called on the new thread, selects the calling thread's role and
    current CUDA stream there: a role's work runs on its own stream (e.g. one of its green
    context), and CUDA's current stream, like the role, is per thread.
    """
    role = _thread.role
    if role is None:
        return None
    import torch

    stream = torch.cuda.current_stream()

    def enter() -> None:
        set_inference_role(role)
        torch.cuda.set_stream(stream)

    return enter


@contextmanager
def inference_role(role: Optional[Hashable]) -> Iterator[None]:
    """Select the calling thread's inference role for the duration of the block."""
    previous = _thread.role
    _thread.role = role
    try:
        yield
    finally:
        _thread.role = previous


# class -> {attribute name: the class in its MRO that declares the attribute role-scoped}
_OWNERS: Dict[type, Dict[str, type]] = {}
# declaring class -> {attribute name: declared value}
_DEFAULTS: Dict[type, Dict[str, Any]] = {}
# (declaring class, role) -> {attribute name: the role's value}
_VALUES: Dict[Tuple[type, Hashable], Dict[str, Any]] = {}
_lock = threading.Lock()
_NONE: Dict[str, type] = {}


# Containers whose own `copy()` gives an independent copy.
_CONTAINERS = (
    dict,
    list,
    set,
    weakref.WeakSet,
    weakref.WeakKeyDictionary,
    weakref.WeakValueDictionary,
)


def _copy(value: Any) -> Any:
    """A copy of a declared value whose contents a role can change alone. `copy.copy`
    is not one for every container: a copied `WeakSet` shares its members' storage."""
    if isinstance(value, _CONTAINERS):
        return value.copy()
    return copy.copy(value)


def _role_values(owner: type, role: Hashable) -> Dict[str, Any]:
    values = _VALUES.get((owner, role))
    if values is None:
        with _lock:
            # A role starts from the declared values; containers are copied so roles
            # never share one.
            values = _VALUES.setdefault(
                (owner, role), {n: _copy(v) for n, v in _DEFAULTS[owner].items()}
            )
    return values


class RoleScopedMeta(type):
    """Metaclass of classes whose `_role_scoped` attributes are kept per inference role.

    List the attributes in a `_role_scoped` tuple in the class body, next to their
    declared values. Subclasses inherit the scoping of their bases' attributes. Reads
    through an instance (`self.name`) bypass the metaclass: access role-scoped
    attributes through the class.
    """

    def __init__(cls, name, bases, namespace, **kwargs):
        super().__init__(name, bases, namespace, **kwargs)
        scoped = namespace.get("_role_scoped", ())
        missing = [n for n in scoped if n not in namespace]
        if missing:
            raise TypeError(f"{name} declares role-scoped attributes without values: {missing}")
        _DEFAULTS[cls] = {n: namespace[n] for n in scoped}
        owners = {}
        for base in reversed(cls.__mro__[1:]):
            owners.update(_OWNERS.get(base, {}))
        owners.update({n: cls for n in scoped})
        _OWNERS[cls] = owners

    def __getattribute__(cls, name):
        role = _thread.role
        if role is not None:
            owner = _OWNERS.get(cls, _NONE).get(name)
            if owner is not None:
                return _role_values(owner, role)[name]
        return type.__getattribute__(cls, name)

    def __setattr__(cls, name, value):
        role = _thread.role
        if role is not None:
            owner = _OWNERS.get(cls, _NONE).get(name)
            if owner is not None:
                _role_values(owner, role)[name] = value
                return
        type.__setattr__(cls, name, value)

    def __delattr__(cls, name):
        role = _thread.role
        if role is not None:
            owner = _OWNERS.get(cls, _NONE).get(name)
            if owner is not None:
                # Back to the declared value.
                _role_values(owner, role)[name] = copy.copy(_DEFAULTS[owner][name])
                return
        type.__delattr__(cls, name)
