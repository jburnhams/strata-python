"""App-agnostic API DTOs, store-backed `TemplateService`, and FastAPI router factory for `/api/v1/templates`.

Stays free of SQLAlchemy and FastAPI imports at module import time (`TemplateStore` is type-only, `IntegrityError` is
loaded inside `save_version`, and `fastapi` is imported inside `make_templates_router`)."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from strata_python.contracts import ApiModel
from strata_python.tasks.flight import Conflict
from strata_python.templates.model import (
    GeneratorRegistry,
    RoundTemplate,
    TemplateAuthor,
    TemplateStatus,
    VerificationContext,
    VerificationReport,
    VerifyMode,
)
from strata_python.templates.runtime import (
    DEFAULT_MAX_CHOICES,
    DEFAULT_MIN_CHOICES,
    DEFAULT_SEED_LIMIT,
    BlindTemplateRoundOut,
    ItemVerdict,
    RuntimeTemplate,
    TemplateCheckIn,
    TemplateCheckOut,
    TemplateRoundOut,
    blind_built_round_to_api,
    build_template_round,
    built_round_to_api,
    check_template_response,
    has_db_templates,
    validate_round_bounds,
)
from strata_python.templates.verify import verify_template

if TYPE_CHECKING:
    from fastapi import APIRouter
    from fastapi.params import Depends

    from strata_python.templates.store import StoredTemplate, StoredVersion, TemplateStore

SAVE_RETRY_ATTEMPTS = 3


class TemplateConflictError(Conflict):
    """Raised when concurrent `save_version` attempts repeatedly hit unique-constraint conflicts."""


class CapabilitiesOut(ApiModel):
    generators: list[dict[str, Any]]
    input_sources: list[str]
    snapshots: dict[str, str]


class VerifyIn(BaseModel):
    spec: dict[str, Any]
    mode: VerifyMode = "draft"
    seeds: int | None = Field(default=None, ge=0, le=5000)


class VerifyVersionIn(BaseModel):
    mode: VerifyMode = "draft"
    seeds: int | None = Field(default=None, ge=0, le=5000)


class SaveVersionIn(BaseModel):
    spec: dict[str, Any]
    author: TemplateAuthor = "human"
    author_run_id: str | None = None
    note: str | None = None
    seeds: int | None = Field(default=None, ge=1, le=5000)


class PublishIn(BaseModel):
    version: int = Field(ge=1)
    note: str = ""
    seeds: int | None = Field(default=None, ge=1, le=5000)


class StartTrialIn(BaseModel):
    version: int = Field(ge=1)
    meta: dict[str, Any] | None = None
    note: str | None = None


class PromoteTrialIn(BaseModel):
    note: str | None = None
    expected_version: int | None = Field(default=None, ge=1)
    expected_run_id: str | None = None
    seeds: int | None = Field(default=None, ge=1, le=5000)


class QuarantineTrialIn(BaseModel):
    reason: str = Field(min_length=1)
    meta: dict[str, Any] | None = None
    expected_version: int | None = Field(default=None, ge=1)
    expected_run_id: str | None = None
    note: str | None = None


class RollbackLiveIn(BaseModel):
    version: int | None = Field(default=None, ge=1)
    expected_live_version: int | None = Field(default=None, ge=1)
    note: str | None = None
    seeds: int | None = Field(default=None, ge=1, le=5000)


class TemplateSummary(ApiModel):
    id: str
    status: TemplateStatus
    live_version: int | None
    latest_version: int
    note: str
    updated_at: datetime
    trial_version: int | None = None
    trial_meta: dict[str, Any] | None = None


class TemplateVersionOut(ApiModel):
    template_id: str
    version: int
    content_hash: str
    author: str
    author_run_id: str | None
    review_summary: dict[str, Any] | None
    spec: dict[str, Any]
    created_at: datetime


class TemplateDetail(TemplateSummary):
    live: TemplateVersionOut | None
    latest: TemplateVersionOut | None
    trial: TemplateVersionOut | None = None


class SaveVersionOut(ApiModel):
    version: TemplateVersionOut
    report: VerificationReport


class PublishOut(ApiModel):
    template: TemplateSummary
    report: VerificationReport


def _summary(row: StoredTemplate) -> TemplateSummary:
    return TemplateSummary(
        id=row.id,
        status=row.status,
        live_version=row.live_version,
        latest_version=row.latest_version,
        note=row.note,
        updated_at=row.updated_at,
        trial_version=row.trial_version,
        trial_meta=row.trial_meta,
    )


def _version_out(row: StoredVersion) -> TemplateVersionOut:
    return TemplateVersionOut(
        template_id=row.template_id,
        version=row.version,
        content_hash=row.content_hash,
        author=row.author,
        author_run_id=row.author_run_id,
        review_summary=row.review_summary,
        spec=row.spec.model_dump(mode="json"),
        created_at=row.created_at,
    )


def verification_summary(report: VerificationReport) -> dict[str, Any]:
    """Return a compact JSON-ready summary of a `VerificationReport` for `review_summary` columns."""
    return {
        "ok": report.ok,
        "mode": report.mode,
        "content_hash": report.content_hash,
        "snapshots": dict(report.snapshots),
        "errors": sum(1 for i in report.issues if i.severity == "error"),
        "warnings": sum(1 for i in report.issues if i.severity == "warning"),
        "issue_codes": sorted({i.code for i in report.issues}),
    }


class TemplateService:
    """Store-backed CRUD, verification, and publish workflow over `TemplateStore` and `GeneratorRegistry`."""

    def __init__(
        self,
        store: TemplateStore,
        registry: GeneratorRegistry,
        context_factory: Callable[[VerifyMode], VerificationContext],
        *,
        input_sources: Collection[str] = (),
    ) -> None:
        self.store = store
        self.registry = registry
        self.context_factory = context_factory
        self.input_sources = tuple(sorted(input_sources))

    def capabilities(self) -> CapabilitiesOut:
        ctx = self.context_factory("draft")
        return CapabilitiesOut(
            generators=self.registry.capabilities(),
            input_sources=list(self.input_sources),
            snapshots=dict(ctx.snapshots),
        )

    def list_templates(self, *, status: TemplateStatus | None = None) -> list[TemplateSummary]:
        return [_summary(r) for r in self.store.list_templates(status=status)]

    def live_ids(self) -> list[str] | None:
        """Return live template IDs when `store` has rows, else None so callers can defer to legacy defaults."""
        if not has_db_templates(self.store):
            return None
        return sorted(r.id for r in self.store.list_templates(status="live") if r.live_version is not None)

    def list_versions(self, template_id: str) -> list[TemplateVersionOut] | None:
        if self.store.get_template(template_id) is None:
            return None
        return [_version_out(v) for v in reversed(self.store.list_versions(template_id))]

    def get_template(self, template_id: str) -> TemplateDetail | None:
        row = self.store.get_template(template_id)
        if row is None:
            return None
        live = self.store.get_version(template_id, row.live_version) if row.live_version is not None else None
        latest = self.store.get_version(template_id, row.latest_version)
        trial = self.store.get_version(template_id, row.trial_version) if row.trial_version is not None else None
        return TemplateDetail(
            **_summary(row).model_dump(),
            live=None if live is None else _version_out(live),
            latest=None if latest is None else _version_out(latest),
            trial=None if trial is None else _version_out(trial),
        )

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        *,
        mode: VerifyMode = "draft",
        seeds: int | None = None,
    ) -> VerificationReport:
        ctx = self.context_factory(mode)
        return verify_template(spec, self.registry, ctx, mode=mode, seeds=seeds)

    def save_version(
        self,
        template_id: str,
        body: SaveVersionIn,
    ) -> tuple[SaveVersionOut | None, VerificationReport]:
        """Verify `body.spec` in `draft` mode and persist an immutable revision when `report.ok`.

        Retries `store.save_version` up to three times on `IntegrityError` before raising `TemplateConflictError`."""
        report = self.verify_spec(body.spec, mode="draft", seeds=body.seeds)
        if not report.ok:
            return None, report
        spec = RoundTemplate.model_validate(body.spec)
        if spec.id != template_id:
            raise ValueError(f"spec id {spec.id!r} does not match path template id {template_id!r}")
        from sqlalchemy.exc import IntegrityError

        last_err: IntegrityError | None = None
        for _ in range(SAVE_RETRY_ATTEMPTS):
            try:
                stored = self.store.save_version(
                    spec,
                    author=body.author,
                    author_run_id=body.author_run_id,
                    review_summary=verification_summary(report),
                    note=body.note,
                )
                return SaveVersionOut(version=_version_out(stored), report=report), report
            except IntegrityError as exc:
                last_err = exc
        raise TemplateConflictError(f"concurrent version conflict for template {template_id}") from last_err

    def verify_version(
        self,
        template_id: str,
        version: int,
        *,
        mode: VerifyMode = "draft",
        seeds: int | None = None,
    ) -> VerificationReport | None:
        stored = self.store.get_version(template_id, version)
        if stored is None:
            return None
        ctx = self.context_factory(mode)
        return verify_template(stored.spec, self.registry, ctx, mode=mode, seeds=seeds)

    def publish_version(
        self,
        template_id: str,
        body: PublishIn,
    ) -> tuple[PublishOut | None, VerificationReport | None]:
        """Verify `body.version` in `publish` mode before promoting it live.

        Per `TemplateStore.publish`, an existing draft `review_summary` is preserved; the publish-mode report is
        returned in `PublishOut.report`."""
        report = self.verify_version(template_id, body.version, mode="publish", seeds=body.seeds)
        if report is None:
            return None, None
        if not report.ok:
            return None, report
        updated = self.store.publish(
            template_id,
            body.version,
            review_summary=verification_summary(report),
            note=body.note,
        )
        return PublishOut(template=_summary(updated), report=report), report

    def start_trial(self, template_id: str, body: StartTrialIn) -> TemplateSummary:
        """Start a canary trial for `body.version`."""
        return _summary(self.store.start_trial(template_id, body.version, meta=body.meta, note=body.note))

    def promote_trial(
        self,
        template_id: str,
        body: PromoteTrialIn | None = None,
    ) -> tuple[PublishOut | None, VerificationReport | None]:
        """Verify the active `trial_version` in `publish` mode before promoting it to `live_version`."""
        row = self.store.get_template(template_id)
        if row is None:
            return None, None
        if row.status == "retired":
            raise ValueError(f"Template {template_id!r} is retired and cannot be promoted.")
        if row.trial_version is None:
            raise ValueError(f"Template {template_id!r} has no active trial_version.")
        target_ver = row.trial_version
        expected_ver = None if body is None else body.expected_version
        expected_run = None if body is None else body.expected_run_id
        if expected_ver is not None and target_ver != expected_ver:
            raise ValueError(f"Template {template_id!r} trial_version is {target_ver}, expected {expected_ver}.")
        current_run = None if row.trial_meta is None else row.trial_meta.get("run_id")
        if expected_run is not None and current_run != expected_run:
            raise ValueError(f"Template {template_id!r} trial run_id is {current_run!r}, expected {expected_run!r}.")
        seeds = None if body is None else body.seeds
        report = self.verify_version(template_id, target_ver, mode="publish", seeds=seeds)
        if report is None:
            return None, None
        if not report.ok:
            return None, report
        updated = self.store.promote_trial(
            template_id,
            review_summary=verification_summary(report),
            expected_version=target_ver,
            expected_run_id=current_run if expected_run is None and isinstance(current_run, str) else expected_run,
            note=None if body is None else body.note,
        )
        return PublishOut(template=_summary(updated), report=report), report

    def quarantine_trial(self, template_id: str, body: QuarantineTrialIn) -> TemplateSummary:
        """Quarantine an active trial back to `draft` or clear `trial_version` while keeping `live_version` serving."""
        return _summary(
            self.store.quarantine_trial(
                template_id,
                reason=body.reason,
                meta=body.meta,
                expected_version=body.expected_version,
                expected_run_id=body.expected_run_id,
                note=body.note,
            )
        )

    def rollback_live(
        self,
        template_id: str,
        body: RollbackLiveIn | None = None,
    ) -> tuple[PublishOut | None, VerificationReport | None]:
        """Verify the target rollback revision in `publish` mode before making it live.

        Pass explicit `version` and `expected_live_version` when retries must be idempotent."""
        row = self.store.get_template(template_id)
        if row is None:
            return None, None
        if row.status == "retired":
            raise ValueError(f"Template {template_id!r} is retired and cannot be rolled back.")
        if row.live_version is None:
            raise ValueError(f"Template {template_id!r} has no live_version to roll back.")
        expected_live = None if body is None else body.expected_live_version
        if expected_live is not None and row.live_version != expected_live:
            raise ValueError(f"Template {template_id!r} live_version is {row.live_version}, expected {expected_live}.")
        req_ver = None if body is None else body.version
        if req_ver is None:
            prior = None if row.trial_meta is None else row.trial_meta.get("prior_live_version")
            if not isinstance(prior, int) or isinstance(prior, bool) or prior < 1:
                raise ValueError(f"Template {template_id!r} has no recorded prior_live_version to roll back to.")
            target_ver = prior
        else:
            target_ver = req_ver
        seeds = None if body is None else body.seeds
        report = self.verify_version(template_id, target_ver, mode="publish", seeds=seeds)
        if report is None:
            return None, None
        if not report.ok:
            return None, report
        updated = self.store.rollback_live(
            template_id,
            version=target_ver,
            expected_live_version=row.live_version,
            note=None if body is None else body.note,
        )
        return PublishOut(template=_summary(updated), report=report), report

    def template_round(
        self,
        template_id: str,
        *,
        version: int | None = None,
        level: int | None = None,
        choices: int | None = None,
        seed: int | None = None,
        tries: int | None = None,
        include_draft: bool = True,
        fallback: Mapping[str, RuntimeTemplate] | None = None,
        seed_limit: int = DEFAULT_SEED_LIMIT,
        min_choices: int = DEFAULT_MIN_CHOICES,
        max_choices: int = DEFAULT_MAX_CHOICES,
        strip_stimulus_keys: Collection[str] = ("round",),
    ) -> TemplateRoundOut:
        ctx = self.context_factory("draft")
        built = build_template_round(
            self.store,
            self.registry,
            ctx,
            template_id,
            version=version,
            level=level,
            choices=choices,
            seed=seed,
            seed_limit=seed_limit,
            min_choices=min_choices,
            max_choices=max_choices,
            include_draft=include_draft,
            fallback=fallback,
        )
        return built_round_to_api(built, tries=tries or None, strip_stimulus_keys=strip_stimulus_keys)

    def blind_template_round(
        self,
        template_id: str,
        *,
        version: int | None = None,
        level: int | None = None,
        choices: int | None = None,
        seed: int | None = None,
        tries: int | None = None,
        include_draft: bool = True,
        fallback: Mapping[str, RuntimeTemplate] | None = None,
        seed_limit: int = DEFAULT_SEED_LIMIT,
        min_choices: int = DEFAULT_MIN_CHOICES,
        max_choices: int = DEFAULT_MAX_CHOICES,
        strip_stimulus_keys: Collection[str] = ("round",),
    ) -> BlindTemplateRoundOut:
        """Build a round with answer key, correctness flags, feedback, and place rules stripped."""
        ctx = self.context_factory("draft")
        built = build_template_round(
            self.store,
            self.registry,
            ctx,
            template_id,
            version=version,
            level=level,
            choices=choices,
            seed=seed,
            seed_limit=seed_limit,
            min_choices=min_choices,
            max_choices=max_choices,
            include_draft=include_draft,
            fallback=fallback,
        )
        return blind_built_round_to_api(built, tries=tries or None, strip_stimulus_keys=strip_stimulus_keys)

    def check_response(
        self,
        template_id: str,
        body: TemplateCheckIn,
        *,
        include_draft: bool = True,
        fallback: Mapping[str, RuntimeTemplate] | None = None,
        seed_limit: int = DEFAULT_SEED_LIMIT,
        min_choices: int = DEFAULT_MIN_CHOICES,
        max_choices: int = DEFAULT_MAX_CHOICES,
    ) -> TemplateCheckOut:
        ctx = self.context_factory("draft")
        verdict = check_template_response(
            self.store,
            self.registry,
            ctx,
            template_id,
            version=body.version,
            level=body.level,
            choices=body.choices,
            seed=body.seed,
            response=body.response,
            seed_limit=seed_limit,
            min_choices=min_choices,
            max_choices=max_choices,
            include_draft=include_draft,
            fallback=fallback,
        )
        out = TemplateCheckOut(correct=verdict.correct, score=verdict.score, reason=verdict.reason)
        if isinstance(verdict, ItemVerdict) and verdict.items is not None:
            # Set only when a generator has them, so the answer of every other family is unchanged.
            out.item_statuses = list(verdict.items.statuses)
            out.item_messages = list(verdict.items.messages)
        return out


def make_templates_router(
    service_factory: Callable[[], TemplateService],
    *,
    prefix: str = "/api/v1/templates",
    dependencies: Sequence[Depends] | None = None,
    tags: Sequence[str] = ("templates",),
    include_runtime_routes: bool = False,
    blind_rounds: bool = True,
    include_draft: bool = True,
    runtime_fallback: Callable[[], Mapping[str, RuntimeTemplate]] | None = None,
    seed_limit: int = DEFAULT_SEED_LIMIT,
    min_choices: int = DEFAULT_MIN_CHOICES,
    max_choices: int = DEFAULT_MAX_CHOICES,
    tries_factory: Callable[[], int | None] | None = None,
    strip_stimulus_keys: Collection[str] = ("round",),
) -> APIRouter:
    """Build a FastAPI `APIRouter` implementing the shared `/api/v1/templates` contract.

    `service_factory` is called per request so apps with lazy database initialization or per-request dependencies stay
    clean. Pass `include_runtime_routes=True` to mount `GET /{template_id}/round` and `POST /{template_id}/check`.
    `/round` returns `BlindTemplateRoundOut` (no answer key or correctness flags) by default; pass
    `blind_rounds=False` only for trusted preview or offline-feedback deployments."""
    from fastapi import APIRouter, HTTPException, Query
    from fastapi.responses import JSONResponse

    router = APIRouter(prefix=prefix, tags=list(tags), dependencies=list(dependencies or ()))

    @router.get("/capabilities", response_model=CapabilitiesOut)
    def get_capabilities() -> CapabilitiesOut:  # pyright: ignore[reportUnusedFunction]
        return service_factory().capabilities()

    @router.post("/verify", response_model=VerificationReport)
    def post_verify(body: VerifyIn) -> VerificationReport:  # pyright: ignore[reportUnusedFunction]
        return service_factory().verify_spec(body.spec, mode=body.mode, seeds=body.seeds)

    @router.get("", response_model=list[TemplateSummary])
    def get_templates(status: TemplateStatus | None = None) -> list[TemplateSummary]:  # pyright: ignore[reportUnusedFunction]
        return service_factory().list_templates(status=status)

    @router.get("/{template_id}", response_model=TemplateDetail)
    def get_template(template_id: str) -> TemplateDetail:  # pyright: ignore[reportUnusedFunction]
        detail = service_factory().get_template(template_id)
        if detail is None:
            raise HTTPException(404, f"no template {template_id}")
        return detail

    @router.get("/{template_id}/versions", response_model=list[TemplateVersionOut])
    def get_versions(template_id: str) -> list[TemplateVersionOut]:  # pyright: ignore[reportUnusedFunction]
        versions = service_factory().list_versions(template_id)
        if versions is None:
            raise HTTPException(404, f"no template {template_id}")
        return versions

    @router.post("/{template_id}/versions", response_model=SaveVersionOut, status_code=201)
    def post_version(template_id: str, body: SaveVersionIn) -> Any:  # pyright: ignore[reportUnusedFunction]
        try:
            out, report = service_factory().save_version(template_id, body)
        except TemplateConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if out is None:
            return JSONResponse(status_code=400, content=report.model_dump(mode="json"))
        return out

    @router.post("/{template_id}/versions/{version}/verify", response_model=VerificationReport)
    def post_version_verify(  # pyright: ignore[reportUnusedFunction]
        template_id: str,
        version: int,
        body: VerifyVersionIn,
    ) -> VerificationReport:
        report = service_factory().verify_version(template_id, version, mode=body.mode, seeds=body.seeds)
        if report is None:
            raise HTTPException(404, f"no version {version} for template {template_id}")
        return report

    @router.post("/{template_id}/publish", response_model=PublishOut)
    def post_publish(template_id: str, body: PublishIn) -> Any:  # pyright: ignore[reportUnusedFunction]
        try:
            out, report = service_factory().publish_version(template_id, body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if report is None:
            raise HTTPException(404, f"no version {body.version} for template {template_id}")
        if out is None:
            return JSONResponse(status_code=400, content=report.model_dump(mode="json"))
        return out

    @router.post("/{template_id}/trial", response_model=TemplateSummary)
    def post_start_trial(template_id: str, body: StartTrialIn) -> TemplateSummary:  # pyright: ignore[reportUnusedFunction]
        try:
            return service_factory().start_trial(template_id, body)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/{template_id}/trial/promote", response_model=PublishOut)
    def post_promote_trial(  # pyright: ignore[reportUnusedFunction]
        template_id: str,
        body: PromoteTrialIn | None = None,
    ) -> Any:
        try:
            out, report = service_factory().promote_trial(template_id, body)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if report is None:
            raise HTTPException(404, f"no active trial for template {template_id}")
        if out is None:
            return JSONResponse(status_code=400, content=report.model_dump(mode="json"))
        return out

    @router.post("/{template_id}/trial/quarantine", response_model=TemplateSummary)
    def post_quarantine_trial(  # pyright: ignore[reportUnusedFunction]
        template_id: str,
        body: QuarantineTrialIn,
    ) -> TemplateSummary:
        try:
            return service_factory().quarantine_trial(template_id, body)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/{template_id}/rollback", response_model=PublishOut)
    def post_rollback_live(  # pyright: ignore[reportUnusedFunction]
        template_id: str,
        body: RollbackLiveIn | None = None,
    ) -> Any:
        try:
            out, report = service_factory().rollback_live(template_id, body)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if report is None:
            raise HTTPException(404, f"rollback target not found for template {template_id}")
        if out is None:
            return JSONResponse(status_code=400, content=report.model_dump(mode="json"))
        return out

    if include_runtime_routes:
        round_model: Any = BlindTemplateRoundOut if blind_rounds else TemplateRoundOut

        @router.get("/{template_id}/round", response_model=round_model)
        def get_round(  # pyright: ignore[reportUnusedFunction]
            template_id: str,
            version: int | None = Query(default=None, ge=1),
            level: int | None = Query(default=None, ge=0),
            choices: int | None = Query(default=None, ge=min_choices, le=max_choices),
            seed: int | None = Query(default=None, ge=0, lt=seed_limit),
        ) -> Any:
            svc = service_factory()
            builder = svc.blind_template_round if blind_rounds else svc.template_round
            try:
                return builder(
                    template_id,
                    version=version,
                    level=level,
                    choices=choices,
                    seed=seed,
                    tries=None if tries_factory is None else tries_factory(),
                    include_draft=include_draft,
                    fallback=None if runtime_fallback is None else runtime_fallback(),
                    seed_limit=seed_limit,
                    min_choices=min_choices,
                    max_choices=max_choices,
                    strip_stimulus_keys=strip_stimulus_keys,
                )
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

        @router.post("/{template_id}/check", response_model=TemplateCheckOut, response_model_exclude_unset=True)
        def post_check(template_id: str, body: TemplateCheckIn) -> TemplateCheckOut:  # pyright: ignore[reportUnusedFunction]
            try:
                validate_round_bounds(
                    choices=body.choices,
                    seed=body.seed,
                    min_choices=min_choices,
                    max_choices=max_choices,
                    seed_limit=seed_limit,
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            try:
                return service_factory().check_response(
                    template_id,
                    body,
                    include_draft=include_draft,
                    fallback=None if runtime_fallback is None else runtime_fallback(),
                    seed_limit=seed_limit,
                    min_choices=min_choices,
                    max_choices=max_choices,
                )
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

    return router
