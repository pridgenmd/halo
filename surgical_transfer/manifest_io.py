"""Render a Halo manifest with the quoting the organizer's setup checks expect."""
import yaml


class Quoted(str):
    pass


class ManifestDumper(yaml.SafeDumper):
    pass


ManifestDumper.add_representer(
    Quoted,
    lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:str", str(value), style='"'),
)


def render_manifest(manifest):
    quoted = manifest | {"base_commit": Quoted(manifest["base_commit"]),
                         "extra": {key: Quoted(value) for key, value in manifest["extra"].items()}}
    return yaml.dump(quoted, Dumper=ManifestDumper, sort_keys=False)
