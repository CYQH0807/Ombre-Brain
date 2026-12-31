from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping, Any


class SurfaceMode(str, Enum):
    SPONTANEOUS = "spontaneous"
    SEARCH = "search"
    # 检索，但**不是模型自己决定要查的**：调用方（agent 框架 / hook）每轮
    # 自动发起一次召回并注入上下文。
    #
    # 为什么要单独一档，而不是给检索加个 respect_dont_surface 开关：
    # 「用户主动去查」和「系统每轮自动召回」的区别只存在于调用方，OB 侧看不出来。
    # 那是一个**意图**，而意图是稳定的，标记清单不是——每多一个标记就多一个
    # 布尔参数，最后会攒成一堆彼此无关的开关。声明意图，由这里决定吃哪些标记。
    AUTOMATIC = "automatic"
    IMPORTANCE = "importance"
    DREAM = "dream"


@dataclass(frozen=True)
class SurfaceDecision:
    allowed: bool
    mode: str
    bucket_id: str
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "allowed": self.allowed,
            "mode": self.mode,
            "bucket_id": self.bucket_id,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class SurfacePolicyVM:
    """Deterministic read-side policy for memory surfacing.

    This is deliberately small for Phase 3: Markdown buckets remain canonical,
    and the VM only decides whether a bucket may enter a specific read pool.
    """

    private_types: tuple[str, ...] = ("feel", "plan", "letter", "self", "i")

    @classmethod
    def default(cls) -> "SurfacePolicyVM":
        return cls()

    def evaluate_bucket(
        self,
        bucket: Mapping[str, Any] | None,
        mode: str | SurfaceMode,
        *,
        allow_archived: bool = False,
    ) -> SurfaceDecision:
        normalized_mode = _coerce_mode(mode)
        if not bucket:
            return SurfaceDecision(
                allowed=False,
                mode=normalized_mode.value,
                bucket_id="",
                reasons=("missing_bucket",),
            )

        metadata = bucket.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            metadata = {}
        bucket_id = str(bucket.get("id") or metadata.get("id") or "")
        bucket_type = _metadata_type(metadata)
        reasons: list[str] = []

        if bucket_type == "tombstone" or _truthy(metadata.get("tombstone")):
            reasons.append("tombstone")
        if bucket_type == "archived" and not allow_archived:
            reasons.append("archived")
        if metadata.get("deleted_at"):
            reasons.append("deleted")
        if _truthy(metadata.get("xi_revoked")):
            reasons.append("xi_revoked")
        if _truthy(metadata.get("xi_mark_incomplete")):
            reasons.append("xi_mark_incomplete")
        if metadata.get("xi_superseded_by") or metadata.get("i_superseded_by"):
            if normalized_mode != SurfaceMode.DREAM:
                reasons.append("superseded")

        raw_tags = metadata.get("tags") or []
        if isinstance(raw_tags, str):
            tag_set = {t.strip().lower() for t in raw_tags.split(",") if t.strip()}
        elif isinstance(raw_tags, (list, tuple, set)):
            tag_set = {str(t).strip().lower() for t in raw_tags if str(t).strip()}
        else:
            tag_set = set()

        is_i_candidate = (
            "__i_candidate__" in tag_set
            or bool(str(metadata.get("i_stage") or "").strip())
            or bool(str(metadata.get("i_promoted_to") or "").strip())
        )
        if is_i_candidate and normalized_mode != SurfaceMode.DREAM:
            reasons.append("i_candidate")

        xi_origin = str(metadata.get("xi_origin") or "").strip().lower()
        is_non_reality_dream = (
            _truthy(metadata.get("xi_non_reality"))
            or xi_origin == "dream"
            or "dream" in tag_set
        )
        if is_non_reality_dream and normalized_mode in (
            SurfaceMode.SPONTANEOUS,
            SurfaceMode.AUTOMATIC,
            SurfaceMode.IMPORTANCE,
            SurfaceMode.SEARCH,
        ):
            reasons.append("non_reality_dream")

        # 核心准则与坐标系不可被消化。
        #
        # `digested` 的语义是"这条我消化过了，别再自动浮现"，`pinned` /
        # `permanent` 的语义是"这是核心准则，必须始终在场"，`anchor` 的语义是
        # "这是我的坐标系"。两个标记打在同一个桶上时，后者赢——人生中最重要的
        # 锚点不可被消化。
        #
        # 实际发生过：12 条核心准则里有 2 条带着 digested，于是 breath() 只返回
        # 10 条。看起来像被普通桶挤掉了（旁边确实有普通桶），实际是压根没进候选。
        # 这类静默缺失最难发现——没有报错，只是少了两条。
        #
        # 注意这里只豁免 digested。`anchor` 自身仍然不主动浮现（下面那条规则
        # 保留），豁免的意思是"它不会因为被消化过而从它该出现的地方消失"。
        _never_digested = (
            _truthy(metadata.get("pinned"))
            or bucket_type == "permanent"
            or _truthy(metadata.get("anchor"))
        )

        if normalized_mode in (SurfaceMode.SPONTANEOUS, SurfaceMode.DREAM):
            if _truthy(metadata.get("dont_surface")):
                reasons.append("dont_surface")
            if _truthy(metadata.get("digested")) and not _never_digested:
                reasons.append("digested")
            if _truthy(metadata.get("anchor")):
                reasons.append("anchor")
            if _truthy(metadata.get("protected")):
                reasons.append("protected")
            if bucket_type in self.private_types:
                reasons.append("private_type")
        elif normalized_mode == SurfaceMode.AUTOMATIC:
            # 自动召回 = SEARCH 的可见面，再吃两个「别主动拿给我」的标记。
            #
            # dont_surface 是「让它彻底安静下去」。每轮自动注入正是它要安静的
            # 那个场合。
            #
            # digested 自己的定义就是「从默认/被动浮现及 dream 隐藏，但仍可通过
            # **显式** query 找回」。每轮自动发起的召回按定义不是显式 query——
            # 吃掉它是跟随这个标记既有的定义，不是在这里发明新策略。
            #
            # 不吃 pinned / permanent / anchor / protected：那几个管的是核心准则、
            # 坐标系与防衰减。把它们从 agent 的上下文里静默拿掉，方向正好反了。
            if _truthy(metadata.get("dont_surface")):
                reasons.append("dont_surface")
            if _truthy(metadata.get("digested")) and not _never_digested:
                reasons.append("digested")
        elif normalized_mode == SurfaceMode.IMPORTANCE:
            if _truthy(metadata.get("dont_surface")):
                reasons.append("dont_surface")
            if bucket_type in self.private_types:
                reasons.append("private_type")

        return SurfaceDecision(
            allowed=not reasons,
            mode=normalized_mode.value,
            bucket_id=bucket_id,
            reasons=tuple(reasons),
        )

    def filter_buckets(
        self,
        buckets: Iterable[Mapping[str, Any]],
        mode: str | SurfaceMode,
    ) -> list[Mapping[str, Any]]:
        return [bucket for bucket in buckets if self.evaluate_bucket(bucket, mode).allowed]


def _coerce_mode(mode: str | SurfaceMode) -> SurfaceMode:
    if isinstance(mode, SurfaceMode):
        return mode
    try:
        return SurfaceMode(str(mode or SurfaceMode.SPONTANEOUS.value).lower())
    except ValueError:
        return SurfaceMode.SPONTANEOUS


def _metadata_type(metadata: Mapping[str, Any]) -> str:
    return str(metadata.get("type") or "dynamic").strip().lower()


def _truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


VALID_XI_PURPOSES = frozenset({
    "turn_reply",
    "proactive_contact",
    "background_creation",
    "long_term_review",
    "explicit_user_query",
    "dream_recall",
})


def evaluate_xi_visibility(
    bucket: Mapping[str, Any] | None,
    *,
    purpose: str = "turn_reply",
    domain_key: str | None = None,
    strict_domain: bool = False,
    revoked_targets: set[str] | frozenset[str] | None = None,
    revoked_entries: Iterable[tuple[str, str, str]] | None = None,
    allow_archived: bool = False,
) -> SurfaceDecision:
    """Unified M1 structured visibility evaluation across recall and breath.

    Blocks I candidates, failed-mark buckets, superseded/archived buckets,
    non-reality dreams, cross-domain buckets, and domain-matched revoked
    sources/operations/buckets without blunt keyword banlists so ordinary
    same-word facts remain recallable.

    When ``strict_domain=True``, omitting ``domain_key`` does NOT widen
    permissions: only legacy unscoped buckets (empty ``xi_domain_key``) are
    visible, and domain-bound buckets require an exact domain match.
    """
    clean_purpose = str(purpose or "turn_reply").strip().lower()
    if clean_purpose not in VALID_XI_PURPOSES:
        clean_purpose = "turn_reply"
    if clean_purpose == "dream_recall":
        mode = SurfaceMode.DREAM
    elif clean_purpose == "explicit_user_query":
        mode = SurfaceMode.SEARCH
    else:
        mode = SurfaceMode.AUTOMATIC
    base = SurfacePolicyVM.default().evaluate_bucket(
        bucket,
        mode=mode,
        allow_archived=allow_archived,
    )
    reasons = list(base.reasons)
    if not isinstance(bucket, Mapping):
        return base
    metadata = bucket.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    bucket_id = str(bucket.get("id") or metadata.get("id") or "")
    bucket_dom = str(metadata.get("xi_domain_key") or "").strip()
    clean_query_dom = str(domain_key or "").strip()

    # Strict cross-domain isolation:
    # - With domain_key: bucket_dom MUST exactly match clean_query_dom.
    # - With strict_domain=True and empty domain_key: ONLY legacy unscoped buckets
    #   (bucket_dom == "") are visible; omitting domain_key never widens access.
    if clean_query_dom:
        if bucket_dom != clean_query_dom:
            reasons.append("domain_mismatch")
    elif strict_domain and bucket_dom:
        reasons.append("domain_mismatch")

    # Collect all identity anchors for revocation matching (including merged operation IDs).
    refs = metadata.get("xi_source_refs") or []
    if isinstance(refs, str):
        refs = [r.strip() for r in refs.split(",") if r.strip()]
    elif isinstance(refs, (list, tuple, set)):
        refs = [str(r).strip() for r in refs if str(r).strip()]
    else:
        refs = []
    op_ids = metadata.get("xi_operation_ids") or []
    if isinstance(op_ids, str):
        op_ids = [o.strip() for o in op_ids.split(",") if o.strip()]
    elif isinstance(op_ids, (list, tuple, set)):
        op_ids = [str(o).strip() for o in op_ids if str(o).strip()]
    else:
        op_ids = []
    op_recs = metadata.get("xi_operation_records")
    if isinstance(op_recs, Mapping):
        op_ids.extend(str(k).strip() for k in op_recs.keys() if str(k).strip())
    op_id = str(metadata.get("xi_operation_id") or "").strip()
    check_ids = {cid for cid in (bucket_id, op_id, *op_ids, *refs) if cid}

    # Active revocation check across bucket_id, all operation_ids, and root source_refs.
    if revoked_targets and (check_ids & set(revoked_targets)):
        if "xi_revoked" not in reasons:
            reasons.append("xi_revoked")

    if revoked_entries:
        for row_dom, target_id, scope in revoked_entries:
            if not target_id or target_id not in check_ids:
                continue
            row_dom_clean = str(row_dom or "").strip()
            # Domain-scoped revocations only affect buckets in that exact domain;
            # unscoped revocations only affect unscoped buckets.
            if row_dom_clean != bucket_dom:
                continue
            if scope == "retract_memory_and_use" or (
                scope in ("forbid_proactive_mention", "cancel_reminder", "pause_until_day_end")
                and clean_purpose == "proactive_contact"
            ):
                if "xi_revoked" not in reasons:
                    reasons.append("xi_revoked")
                break

    if clean_purpose in ("turn_reply", "proactive_contact"):
        if _truthy(metadata.get("digested")) and "digested" not in reasons:
            reasons.append("digested")
        if _truthy(metadata.get("dont_surface")) and "dont_surface" not in reasons:
            reasons.append("dont_surface")

    return SurfaceDecision(
        allowed=not reasons,
        mode=clean_purpose,
        bucket_id=bucket_id,
        reasons=tuple(reasons),
    )
