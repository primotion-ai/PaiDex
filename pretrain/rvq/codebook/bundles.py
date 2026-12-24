"""Read the row selection published in a video32 manifest."""
def bundle_of(entry):
    prefix, bundle, suffix = entry["labels"].split("/", 2)
    if prefix != "bundles" or not suffix.startswith("packs/"):
        raise ValueError(f"Unexpected labels path: {entry['labels']}")
    return bundle


def domain_of(bundle):
    if bundle == "egostandard":
        return "egostand"
    if bundle.startswith("human_"):
        return "human"
    if bundle in ("previous", "remaining") or bundle.startswith("egoscale_"):
        return "egoscale"
    raise ValueError(f"Unknown video32 bundle: {bundle}")


def row_indices(entry):
    length = entry["length"]
    if not 1 <= length <= 32:
        raise ValueError(f"Invalid pack length: {entry}")
    if "row_mask" not in entry:
        return list(range(length))
    mask = entry["row_mask"]
    if mask <= 0 or mask.bit_length() > 32 or mask.bit_count() != length:
        raise ValueError(f"Invalid video32 row mask: {entry}")
    return [i for i in range(mask.bit_length()) if mask & (1 << i)]
