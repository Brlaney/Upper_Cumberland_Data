from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class CountySpec:
    county_name: str
    slug: str
    state_fips: str
    county_fips: str
    region_slug: str

    @property
    def county_geoid(self) -> str:
        return f"{self.state_fips}{self.county_fips}"

    def to_dict(self) -> Dict[str, str]:
        return {
            "county_name": self.county_name,
            "slug": self.slug,
            "state_fips": self.state_fips,
            "county_fips": self.county_fips,
            "county_geoid": self.county_geoid,
            "region_slug": self.region_slug,
        }

    @classmethod
    def from_mapping(cls, payload: Dict[str, Any], region_slug: str) -> "CountySpec":
        county_name = str(payload.get("county_name", "")).strip()
        state_fips = str(payload.get("state_fips", "")).strip().zfill(2)
        county_fips = str(payload.get("county_fips", "")).strip().zfill(3)
        slug = str(payload.get("slug", "")).strip() or _slugify_county_name(county_name)
        if not county_name:
            raise ValueError("County manifest entry missing county_name.")
        if not state_fips.isdigit() or len(state_fips) != 2:
            raise ValueError(f"Invalid state_fips for {county_name}: {state_fips}")
        if not county_fips.isdigit() or len(county_fips) != 3:
            raise ValueError(f"Invalid county_fips for {county_name}: {county_fips}")
        if not slug:
            raise ValueError(f"Unable to derive slug for {county_name}")
        return cls(
            county_name=county_name,
            slug=slug,
            state_fips=state_fips,
            county_fips=county_fips,
            region_slug=region_slug,
        )


@dataclass(frozen=True)
class RegionManifest:
    region_slug: str
    counties: List[CountySpec]


def load_region_manifest(path: Path, *, expected_region_slug: Optional[str] = None) -> RegionManifest:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    region_slug = str(payload.get("region_slug", "")).strip()
    if not region_slug:
        raise ValueError(f"Region manifest missing region_slug: {path}")
    if expected_region_slug and region_slug != expected_region_slug:
        raise ValueError(f"Manifest region {region_slug} does not match expected {expected_region_slug}")

    counties = [CountySpec.from_mapping(item, region_slug) for item in payload.get("counties", [])]
    if not counties:
        raise ValueError(f"Region manifest has no counties: {path}")

    _validate_unique(counties, attr="slug", label="county slug")
    _validate_unique(counties, attr="county_geoid", label="county geoid")
    return RegionManifest(region_slug=region_slug, counties=counties)


def select_counties(region: RegionManifest, county_slugs: Optional[Iterable[str]] = None) -> List[CountySpec]:
    if county_slugs is None:
        return list(region.counties)

    wanted = [str(slug).strip() for slug in county_slugs if str(slug).strip()]
    by_slug = {county.slug: county for county in region.counties}
    missing = [slug for slug in wanted if slug not in by_slug]
    if missing:
        raise ValueError(f"Unknown county slug(s): {missing}")
    return [by_slug[slug] for slug in wanted]


def build_county_output_dir(output_root: Path, county: CountySpec) -> Path:
    return output_root / "by_county" / county.slug


def build_region_output_dir(output_root: Path, region_slug: str) -> Path:
    return output_root / "regions" / region_slug


def _validate_unique(counties: List[CountySpec], *, attr: str, label: str) -> None:
    seen: Dict[str, CountySpec] = {}
    for county in counties:
        value = getattr(county, attr)
        if value in seen:
            raise ValueError(f"Duplicate {label} in manifest: {value}")
        seen[value] = county


def _slugify_county_name(county_name: str) -> str:
    base = county_name.lower().replace(", tennessee", "").replace(" county", "")
    base = re.sub(r"[^a-z0-9]+", "_", base)
    return base.strip("_")
