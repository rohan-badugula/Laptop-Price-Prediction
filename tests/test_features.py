from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from laptop_price.features import (
    build_screen_features,
    extract_memory_breakdown,
    normalize_os,
    parse_resolution,
)


def test_parse_resolution():
    assert parse_resolution("IPS Panel Retina Display 2560x1600") == (2560, 1600)


def test_memory_breakdown_ssd_and_hdd():
    hdd, ssd = extract_memory_breakdown("1TB HDD + 256GB SSD")
    assert hdd == 1000
    assert ssd == 256


def test_screen_features_has_ppi_and_flags():
    screen = build_screen_features("IPS Panel Touchscreen 1920x1080", 15.6)
    assert screen.touchscreen == 1
    assert screen.ips == 1
    assert screen.ppi > 100


def test_os_normalization():
    assert normalize_os("Windows 10") == "Windows"
    assert normalize_os("macOS") == "Mac"
    assert normalize_os("Ubuntu") == "Other"
