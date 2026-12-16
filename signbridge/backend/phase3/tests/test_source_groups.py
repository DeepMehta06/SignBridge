import pytest

from backend.phase3.data.source_groups import source_group


@pytest.mark.parametrize(
    "uid, group",
    [
        ("1782bea75c7d-1", "1782bea75c7d"),
        ("1782bea75c7d-112", "1782bea75c7d"),
        ("TDNWIU8uoVU--18", "TDNWIU8uoVU"),
        ("vJ6-7yqLuL4_w", "vJ6-7yqLuL4"),
        ("vJ6-7yqLuL4_d", "vJ6-7yqLuL4"),
        ("OuZjUm2yUB0_e4", "OuZjUm2yUB0"),
        ("SXy03IAmr_A_e2", "SXy03IAmr_A"),
        ("A-AAAAa9AaA--3", "A-AAAAa9AaA"),
    ],
)
def test_source_group(uid, group):
    assert source_group(uid) == group


def test_dictionary_family_shares_one_group():
    assert len({source_group(f"vJ6-7yqLuL4_{s}") for s in ("w", "d", "e1", "e2")}) == 1


def test_unknown_pattern_is_its_own_group():
    assert source_group("weird") == "weird"
