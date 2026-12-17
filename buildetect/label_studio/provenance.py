"""Separate individually submitted Label Studio choices from prediction carryovers."""

DIRECT = "manual_or_edited"
ACCEPTED = "submitted_unchanged"
EXCLUSIONS = frozenset({"invalid", "uncertain"})


def evidence(annotation, task):
    """Only use the image choice's origin, not edits to a different control."""
    entries = {item["from_name"]: item for item in annotation.get("result") or []}
    image = entries.get("images", {})
    choices = image.get("value", {}).get("choices", [])
    choice = choices[0] if len(choices) == 1 else None
    origin = image.get("origin")
    seconds = annotation.get("lead_time")
    if annotation.get("was_cancelled") or not choice:
        kind = "skipped"
    elif annotation.get("bulk_created"):
        kind = "bulk"
    elif seconds and seconds > 0 and origin in ("manual", "prediction-changed"):
        kind = DIRECT
    elif seconds and seconds > 0 and origin == "prediction":
        kind = ACCEPTED
    elif not origin and not seconds and annotation.get("parent_prediction") is not None:
        kind = "prediction_carryover"
    else:
        kind = "unverified"
    data = task["data"]
    return dict(
        project=annotation["project"],
        annotation_id=annotation["id"],
        building_id=data["building_id"],
        first_construction_date=None if choice in EXCLUSIONS else choice,
        exclusion_reason=choice if choice in EXCLUSIONS else None,
        series_contains_deconstructed_building=entries.get("contains_deconstructed", {})
        .get("value", {})
        .get("choices")
        == ["has_unconstructed"],
        origin=origin,
        lead_time=seconds,
        review_kind=kind,
        was_cancelled=annotation.get("was_cancelled", False),
        bulk_created=annotation.get("bulk_created", False),
        created_at=annotation.get("created_at"),
        parent_prediction=annotation.get("parent_prediction"),
        matches_prediction=choice == data["prediction"]
        if choice and data.get("prediction")
        else None,
        matches_reference=choice == data["ground_truth"]
        if choice and data.get("ground_truth")
        else None,
        source=f"project-{annotation['project']}/annotation-{annotation['id']}",
    )
