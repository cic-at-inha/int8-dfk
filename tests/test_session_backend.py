from __future__ import annotations

import pytest

from int8_scf.session import Int8DFK


class _Mol:
    nao = 8
    spin = 0
    charge = 0
    nelectron = 8

    def nao_nr(self):
        return self.nao


def test_backend_default_is_native():
    session = Int8DFK(_Mol(), verbose=False, trace=False)
    assert session.backend_requested == "native"
    assert session.backend_effective is None


def test_auto_is_still_accepted_and_unresolved_before_build():
    session = Int8DFK(_Mol(), backend="auto", verbose=False, trace=False)
    assert session.backend_requested == "auto"
    assert session.backend_effective is None


@pytest.mark.parametrize("backend", ["legacy", "", "automatic", "cuda", None])
def test_backend_rejects_everything_but_native_and_auto(backend):
    with pytest.raises(ValueError, match="native"):
        Int8DFK(_Mol(), backend=backend, verbose=False, trace=False)


def test_legacy_rejection_names_the_replacement():
    with pytest.raises(ValueError) as excinfo:
        Int8DFK(_Mol(), backend="legacy", verbose=False, trace=False)
    message = str(excinfo.value)
    assert "native" in message


def test_session_has_no_legacy_arm():
    session = Int8DFK(_Mol(), verbose=False, trace=False)
    assert not hasattr(session, "_build_legacy")


def test_native_failure_propagates(monkeypatch):
    from int8_scf.native import NativeUnavailableError

    session = Int8DFK(_Mol(), verbose=False, trace=False)

    def explode(*_args, **_kwargs):
        raise NativeUnavailableError("no runtime build")

    monkeypatch.setattr(session, "_check_arch", lambda: None)
    monkeypatch.setattr(session, "_need_ctx", lambda: None)
    monkeypatch.setattr(session, "_build_native", explode)
    with pytest.raises(NativeUnavailableError):
        session.build()
    assert session.backend_effective is None
