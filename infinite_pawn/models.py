"""Data models for Infinite Pawn episodes, shots, queue, and shop ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ShotSpec:
    """One camera cut inside a Pawn Stars deal segment."""

    index: int
    beat: str  # walk_in | customer_confessional | call_buddy | expert_appraisal | brick_confessional | haggle | exit_interview
    set_name: str  # counter_wide | confessional | parking_lot
    speaker: str  # shop cast key, customer, or expert
    speaker_display: str
    voice_description: str
    dialogue: str
    action: str
    camera: str
    keyframe_prompt: str
    include_item: bool = True
    cast_refs: list[str] = field(default_factory=list)
    chyron_title: str = ""
    chyron_subtitle: str = ""
    chyron_badge: str = ""  # e.g. "ASKING: $45,000" or "OFFER: $14"
    frames: int = 124
    sting_before: str = ""  # "" | "blues_short" | "blues_dramatic" | "cash_register"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ShotSpec":
        return cls(
            index=int(raw["index"]),
            beat=str(raw["beat"]),
            set_name=str(raw.get("set_name", "counter_wide")),
            speaker=str(raw.get("speaker", "brick")),
            speaker_display=str(raw.get("speaker_display", raw.get("speaker", "Brick"))),
            voice_description=str(raw.get("voice_description", "")),
            dialogue=str(raw["dialogue"]),
            action=str(raw.get("action", "")),
            camera=str(raw.get("camera", "medium shot, subtle handheld broadcast camera motion")),
            keyframe_prompt=str(raw.get("keyframe_prompt", "")),
            include_item=bool(raw.get("include_item", True)),
            cast_refs=list(raw.get("cast_refs", [])),
            chyron_title=str(raw.get("chyron_title", "")),
            chyron_subtitle=str(raw.get("chyron_subtitle", "")),
            chyron_badge=str(raw.get("chyron_badge", "")),
            frames=int(raw.get("frames", 124)),
            sting_before=str(raw.get("sting_before", "")),
        )


@dataclass
class EpisodeScript:
    """Complete structured beat sheet for one Pawn Stars deal."""

    episode_id: str
    title: str
    item_name: str
    item_visual_prompt: str
    asking_price: int
    appraised_value: int
    final_offer: int
    deal_closed: bool
    customer_name: str
    customer_occupation: str
    customer_visual_prompt: str
    customer_voice: str
    expert_name: str
    expert_credential: str
    expert_visual_prompt: str
    expert_voice: str
    bumper_tagline: str
    history_facts: list[str] = field(default_factory=list)  # 2 short Pawn-Stars-style gold trivia box bullets
    submitted_by: str = ""
    shots: list[ShotSpec] = field(default_factory=list)
    deal_type: str = "sale"
    comedy_angle: str = ""
    script_review: str = ""
    writer_lora: str = ""
    writer_model: str = ""
    writer_effort: str = ""
    video_review: str = ""
    estimated_duration_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["shots"] = [shot.to_dict() for shot in self.shots]
        if not self.script_review:
            data.pop("script_review")
        if not self.writer_lora:
            data.pop("writer_lora")
        if not self.writer_model:
            data.pop("writer_model")
        if not self.writer_effort:
            data.pop("writer_effort")
        if not self.video_review:
            data.pop("video_review")
        if not self.estimated_duration_sec:
            data.pop("estimated_duration_sec")
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EpisodeScript":
        return cls(
            episode_id=str(raw["episode_id"]),
            title=str(raw["title"]),
            item_name=str(raw["item_name"]),
            item_visual_prompt=str(raw["item_visual_prompt"]),
            asking_price=int(raw["asking_price"]),
            appraised_value=int(raw["appraised_value"]),
            final_offer=int(raw["final_offer"]),
            deal_closed=bool(raw["deal_closed"]),
            deal_type=str(raw.get("deal_type", "sale")),
            comedy_angle=str(raw.get("comedy_angle") or ""),
            script_review=str(raw.get("script_review") or ""),
            writer_lora=str(raw.get("writer_lora") or ""),
            writer_model=str(raw.get("writer_model") or ""),
            writer_effort=str(raw.get("writer_effort") or ""),
            video_review=str(raw.get("video_review") or ""),
            estimated_duration_sec=float(raw.get("estimated_duration_sec") or 0),
            customer_name=str(raw["customer_name"]),
            customer_occupation=str(raw["customer_occupation"]),
            customer_visual_prompt=str(raw["customer_visual_prompt"]),
            customer_voice=str(raw["customer_voice"]),
            expert_name=str(raw["expert_name"]),
            expert_credential=str(raw["expert_credential"]),
            expert_visual_prompt=str(raw["expert_visual_prompt"]),
            expert_voice=str(raw["expert_voice"]),
            bumper_tagline=str(raw.get("bumper_tagline", "")),
            history_facts=[str(x).strip() for x in (raw.get("history_facts") or []) if str(x).strip()][:3],
            submitted_by=str(raw.get("submitted_by", "")),
            shots=[ShotSpec.from_dict(s) for s in raw.get("shots", [])],
        )


@dataclass
class EpisodeRecord:
    episode_id: str
    title: str
    item_name: str
    asking_price: int
    appraised_value: int
    final_offer: int
    deal_closed: bool
    status: str  # scripted | rewrite | rendering | archiving | ready | retired | failed | cancelled
    script_json: str
    video_path: str = ""
    thumbnail_path: str = ""
    duration_sec: float = 0.0
    submitted_by: str = ""
    error: str = ""
    created_at: str = ""
    rendered_at: str = ""


@dataclass
class SubmissionRecord:
    id: int
    item_name: str
    asking_price: int
    submitted_by: str
    notes: str
    status: str  # pending | scripted | done
    episode_id: str
    created_at: str
