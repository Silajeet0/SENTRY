"""
tools.py — the tool surface exposed to the LLM-driven orchestrator agent.

Every tool is a plain, synchronous, JSON-in/JSON-out Python function.

"""
import json
from pathlib import Path

from orchestrator import conference_catalog, ikdd_form_catalog, runner, rpa_runner, summary_runner
from orchestrator.registry import REGISTRY

FINAL_OUTPUT_DIR = Path("data/final_output")


def resolve_conference_url(conference: str, year: str) -> dict:
    return conference_catalog.resolve_conference_url(conference, year)


def validate_url(url: str) -> dict:
    return conference_catalog.validate_url(url)


def detect_structure(conference: str, proceeding_url: str = "") -> dict:
    return conference_catalog.detect_structure(conference, proceeding_url)


def run_pipeline(
    conference: str,
    year: str,
    proceeding_url: str = None,
    venue_id: str = None,
    delay: int = 10,
    skip_track_keywords: list = None,
    include_track_keywords: list = None,
    skip_venue_keywords: list = None,
    include_only_venue_keywords: list = None,
    force: bool = False,
) -> dict:
    """
    Exactly one of proceeding_url / venue_id should be given — use venue_id
    for OpenReview-hosted conferences (ICML/ICLR/...), which resolve_conference_url
    returns a venue_id for rather than a proceeding_url. venue_id runs bypass
    scraping entirely (OpenReview's API + ground-truth affiliation data) and
    use skip_venue_keywords/include_only_venue_keywords instead of the
    track-keyword params, which only apply to scraped/grouped conferences.

    Guards against redundant re-extraction: if
    data/final_output/<conference>/<year>/indian_papers_structured.json
    already exists, this returns status="already_extracted" (with the
    existing paper count) INSTEAD of starting a new run. 
    """
    if not force:
        existing_path = Path(f"data/final_output/{conference}/{year}/indian_papers_structured.json")
        if existing_path.exists():
            try:
                existing_count = len(json.loads(existing_path.read_text(encoding="utf-8")))
            except Exception:
                existing_count = None
            return {
                "status": "already_extracted",
                "conference": conference,
                "year": str(year),
                "existing_paper_count": existing_count,
                "message": (
                    f"{conference} {year} already has "
                    f"{existing_count if existing_count is not None else 'some'} extracted "
                    "Indian-affiliated paper(s) on disk — not starting a new extraction run "
                    "automatically. Re-scraping and re-running extraction on every paper again "
                    "is expensive and unnecessary if this data is what was actually wanted. If "
                    "the request was to summarize, email, or submit these papers, use the "
                    "existing data directly (summarize_indian_authors / initiate_form_filler) "
                    "instead of extracting again. Only call run_pipeline again with force=True "
                    "if a genuinely fresh extraction is needed."
                ),
            }

    if venue_id:
        return runner.start_run_openreview(
            conference=conference,
            year=year,
            venue_id=venue_id,
            delay=delay,
            skip_venue_keywords=skip_venue_keywords,
            include_only_venue_keywords=include_only_venue_keywords,
        )
    return runner.start_run(
        conference=conference,
        year=year,
        proceeding_url=proceeding_url,
        delay=delay,
        track_skip_keywords=skip_track_keywords,
        track_include_keywords=include_track_keywords,
    )


def get_run_status(conference: str, year: str) -> dict:
    out_dir = Path(f"data/final_output/{conference}/{year}")
    rec = REGISTRY.get(conference, year)

    result = {
        "conference": conference,
        "year": str(year),
        "orchestrator_state": rec.state if rec else "unknown",
        "stage": rec.stage if rec else "",
        "run_error": rec.error if rec else None,
        "retry_count": rec.retry_count if rec else 0,
    }

    summary_file = out_dir / "summary.json"
    errors_file = out_dir / "errors.json"
    processed_file = out_dir / "processed_papers.json"

    if not processed_file.exists() and not summary_file.exists():
        result["found_output"] = False
        result["message"] = (
            "No output on disk yet for this conference/year — it may still "
            "be extracting links, or hasn't started."
        )
        return result

    result["found_output"] = True

    # Detect stale data
    is_stale = False
    if rec and rec.stage in ("queued", "link_extraction") and rec.started_at:
        if summary_file.exists():
            file_started_at = json.loads(summary_file.read_text(encoding="utf-8")).get("started_at")
            if file_started_at and file_started_at < rec.started_at:
                is_stale = True

    if is_stale:
        result["stale_data"] = True
        result["message"] = (
            "The numbers below are leftover from a PREVIOUS run of this "
            "conference/year — not live progress. The current run is still "
            "extracting/selecting links and hasn't processed any papers yet, "
            "so it hasn't written its own output. Check back once stage "
            "moves past 'link_extraction'."
        )

    if summary_file.exists():
        result["summary"] = json.loads(summary_file.read_text(encoding="utf-8"))

    if processed_file.exists():
        processed = json.loads(processed_file.read_text(encoding="utf-8"))
        result["papers_attempted"] = len(processed)
        breakdown: dict = {}
        for p in processed:
            s = p.get("status", "unknown")
            breakdown[s] = breakdown.get(s, 0) + 1
        result["status_breakdown"] = breakdown

    if errors_file.exists():
        errors = json.loads(errors_file.read_text(encoding="utf-8"))
        result["current_error_count"] = len(errors)
        result["sample_errors"] = errors[:5]

    if not is_stale:
        total_input = result.get("summary", {}).get("total_input_links")
        attempted = result.get("papers_attempted")
        if total_input and attempted is not None:
            result["progress_pct"] = round(100 * attempted / total_input, 1)

    return result


def retry_errors(conference: str, year: str, delay: int = 10) -> dict:
    return runner.start_retry(conference=conference, year=year, delay=delay)


def list_runs() -> dict:
    return {"runs": [r.to_dict() for r in REGISTRY.all()]}


def list_extracted_conferences() -> dict:
    """
    Read-only disk scan — never enqueues or affects anything. Scans
    data/final_output/ for EVERY conference/year that already has a
    completed extraction (indian_papers_structured.json present), e.g. to
    answer "which conferences have already been processed and are on
    disk?" or "what's already extracted?" directly, without running
    anything.

    Deliberately independent of REGISTRY/list_runs: REGISTRY only tracks
    runs enqueued during this orchestrator process's current lifetime, and
    is empty again every time sentry-api restarts (which happens
    automatically on every new commit via sentry-watcher, or manually) —
    so list_runs can under-report older completed work it has no memory
    of, even though the data is still sitting on disk. This tool is the
    authoritative source for "is it actually done and on disk", the same
    way check_existing_summary is for summaries rather than
    list_summary_runs.
    """
    found = []
    if FINAL_OUTPUT_DIR.exists():
        for conf_dir in sorted(FINAL_OUTPUT_DIR.iterdir()):
            if not conf_dir.is_dir():
                continue
            for year_dir in sorted(conf_dir.iterdir()):
                if not year_dir.is_dir():
                    continue
                json_path = year_dir / "indian_papers_structured.json"
                if not json_path.exists():
                    continue
                try:
                    data = json.loads(json_path.read_text(encoding="utf-8"))
                    paper_count = len(data) if isinstance(data, list) else None
                except Exception:
                    paper_count = None
                found.append({
                    "conference": conf_dir.name,
                    "year": year_dir.name,
                    "indian_paper_count": paper_count,
                })

    return {
        "count": len(found),
        "completed_extractions": found,
        "message": (
            f"{len(found)} conference/year(s) already have completed "
            "extraction data on disk." if found else
            "No conference/year has completed extraction data on disk yet."
        ),
    }


# --------------------------------------------------------------------------------------------
# RPA / IKDD (or any other suitable venue, may need some apt modifications) form-filler tools
# --------------------------------------------------------------------------------------------
def resolve_ikdd_form_metadata(conference: str, year: str) -> dict:
    return ikdd_form_catalog.resolve(conference, year)


def initiate_form_filler(
    conference: str,
    year: str,
    venue: str = None,
    month: str = None,
    form_url: str = None,
    refresh_dedup_cache: bool = True,
) -> dict:
    """
    Starts the IKDD (or any other suitable venue) Selenium form-filler (RPA) for one conference/year in
    the background and returns immediately — hundreds of papers at several
    seconds each adds up, so poll get_rpa_status afterwards rather than
    waiting here, same pattern as run_pipeline/get_run_status.

    venue/month must be the EXACT text of the form's dropdown options. If
    either is omitted, this looks them up via resolve_ikdd_form_metadata
    first and only proceeds if that resolves cleanly — never guesses, since
    a wrong dropdown value fails Selenium hard mid-run instead of cleanly
    upfront.
    """
    if not venue or not month:
        meta = ikdd_form_catalog.resolve(conference, year)
        if not meta["resolved"]:
            return {
                "status": "needs_input",
                "conference": conference,
                "year": year,
                "message": meta["message"],
            }
        venue = venue or meta["venue"]
        month = month or meta["month"]

    return rpa_runner.start_form_filler(
        conference=conference,
        year=year,
        month=month,
        venue=venue,
        form_url=form_url,
        refresh_dedup_cache=refresh_dedup_cache,
    )


def get_rpa_status(conference: str, year: str) -> dict:
    return rpa_runner.get_status(conference, year)


def list_rpa_runs() -> dict:
    return rpa_runner.list_runs()


# ---------------------------------------------------------------------------
# Email-summary tools
# ---------------------------------------------------------------------------
def summarize_indian_authors(conference: str, year: str, refresh_cache: bool = False, force: bool = False) -> dict:
    return summary_runner.start_summary(conference=conference, year=year, refresh_cache=refresh_cache, force=force)


def get_summary_status(conference: str, year: str) -> dict:
    return summary_runner.get_status(conference, year)


def list_summary_runs() -> dict:
    return summary_runner.list_runs()


def check_existing_summary(conference: str = None, year: str = None) -> dict:
    return summary_runner.check_existing_summary(conference=conference, year=year)


# ---------------------------------------------------------------------------
# Standalone affiliation-gate tool
# ---------------------------------------------------------------------------
def verify_indian_affiliations(conference: str, year: str) -> dict:
    from evaluation.affiliation_gate import run_gate

    try:
        result = run_gate(conference=conference, year=year)
    except FileNotFoundError as e:
        return {"status": "no_extracted_data", "conference": conference, "year": year, "message": str(e)}

    return {
        "status": "checked",
        "conference": conference,
        "year": year,
        "total_papers": result["total_papers"],
        "verified_count": result["verified_count"],
        "flagged_count": result["flagged_count"],
        "flagged_papers": result["flagged_papers"],
        "need_human_review_path": result["need_human_review_path"],
    }


# ---------------------------------------------------------------------------
# Dispatch table + OpenAI-style function-calling schemas
# ---------------------------------------------------------------------------
def query_scholarly_knowledge(question: str, mode: str = "hybrid", target: str = "auto",
                              filters: dict = None, k: int = 5, semantic_query: str = None,
                              min_similarity: float = 0.25) -> dict:
    """Chat retrieval uses the service cutoff, not a model-invented confidence.

    Accept the old argument for outstanding tool calls in conversation history.
    Direct HTTP clients can still explicitly tune their similarity cutoff.
    """
    from rag.service import query_knowledge
    if isinstance(semantic_query, str) and not semantic_query.strip():
        semantic_query = None
    result = query_knowledge(question, mode, target, filters, k, semantic_query)
    if min_similarity != result["min_similarity"]:
        result["query_adjustments"].append("Chat uses the service similarity cutoff; ignored model-supplied min_similarity.")
    return result


def get_knowledge_status() -> dict:
    from rag.service import knowledge_status
    return knowledge_status()


TOOL_FUNCTIONS = {
    "query_scholarly_knowledge": query_scholarly_knowledge,
    "get_knowledge_status": get_knowledge_status,
    "resolve_conference_url": resolve_conference_url,
    "validate_url": validate_url,
    "detect_structure": detect_structure,
    "run_pipeline": run_pipeline,
    "get_run_status": get_run_status,
    "retry_errors": retry_errors,
    "list_runs": list_runs,
    "list_extracted_conferences": list_extracted_conferences,
    "resolve_ikdd_form_metadata": resolve_ikdd_form_metadata,
    "initiate_form_filler": initiate_form_filler,
    "get_rpa_status": get_rpa_status,
    "list_rpa_runs": list_rpa_runs,
    "summarize_indian_authors": summarize_indian_authors,
    "get_summary_status": get_summary_status,
    "list_summary_runs": list_summary_runs,
    "check_existing_summary": check_existing_summary,
    "verify_indian_affiliations": verify_indian_affiliations,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "query_scholarly_knowledge",
            "description": "Search already-indexed SENTRY papers, authors, institutions and collaborations using vector, graph or hybrid RAG. Use for questions like who works on GNN in India; do not start extraction. Results carry paper citations and observed affiliations. Not exhaustive counts or proof of current employment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The user's complete research question."},
                    "semantic_query": {"type": "string", "description": "Topic words for semantic search for the current user question, e.g. graph neural networks. Omit for author-only or other exact entity questions; do not reuse a previous turn's topic."},
                    "mode": {"type": "string", "enum": ["vector", "graph", "hybrid"], "description": "Use hybrid or vector for topic searches. Graph is only for exact entities or stored categories without semantic_query."},
                    "target": {"type": "string", "enum": ["auto", "authors", "papers", "organizations"]},
                    "k": {"type": "integer", "minimum": 1, "maximum": 20},
                    "filters": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "country": {"type": "string"}, "state": {"type": "string"},
                            "conference": {"type": "string"}, "year": {"type": "integer"},
                            "year_min": {"type": "integer"}, "year_max": {"type": "integer"},
                            "organization_id": {"type": "string"}, "organization_type": {"type": "string"},
                            "author_id": {"type": "string"}, "author_name": {"type": "string", "description": "Exact normalized author name; use this when the user names an author. It returns papers containing that author and their observed coauthors."}, "topic": {"type": "string", "description": "Stored KG category only, with ML/NLP aliases accepted. Prefer semantic_query for domain questions including ML, NLP, RL and GNN. Unstored categories fall back to semantic retrieval."},
                            "india_evidence": {"type": "string", "enum": ["pipeline", "trusted"], "description": "Requires country India. pipeline includes SENTRY's prior author-specific decisions; trusted requires resolved approved institutions."}
                        }
                    }
                },
                "required": ["question"], "additionalProperties": False
            }
        }
    },
    {
        "type": "function", "function": {
            "name": "get_knowledge_status",
            "description": "Inspect indexed corpus coverage, graph node counts, vector freshness, incomplete records and source conflicts. Does not load models or start extraction.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "resolve_conference_url",
            "description": (
                "Resolve a conference name + year to its proceedings URL. "
                "Never guesses ACM/IEEE proceeding URLs (per-instance DOIs "
                "with no stable pattern across years) — returns "
                "resolved=false and asks for the URL directly in that case."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {
                        "type": "string",
                        "description": "Conference name, e.g. 'NeurIPS', 'ICML', 'ACL', 'ACM_KDD', 'IEEE-ICDM', 'AAAI'.",
                    },
                    "year": {"type": "string", "description": "Conference year, e.g. '2025'."},
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_url",
            "description": "Check that a proceedings URL is reachable before spending time scraping it.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_structure",
            "description": (
                "Determine which scraping path a conference will take: "
                "'flat' (NeurIPS/IEEE-style — one link per paper) or "
                "'grouped' (ACL/ACM/OpenReview-style — papers organized "
                "under tracks/sessions that get filtered before scraping)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "proceeding_url": {
                        "type": "string",
                        "description": "Optional — needed to distinguish ACM DL URLs from other grouped sources.",
                    },
                },
                "required": ["conference"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_pipeline",
            "description": (
                "Start the SENTRY extraction pipeline for one conference/year "
                "in the background and return immediately — a full run over "
                "hundreds of papers can take a long time, so poll "
                "get_run_status afterwards rather than waiting here. "
                "IMPORTANT — checks for existing data first: if "
                "indian_papers_structured.json already exists for this "
                "conference/year, this returns status='already_extracted' "
                "with the existing paper count INSTEAD of starting a new run "
                "— it does NOT silently re-extract. If the actual goal is to "
                "summarize/email/submit an already-extracted conference, call "
                "summarize_indian_authors / initiate_form_filler directly "
                "instead of calling run_pipeline first 'to be safe' — those "
                "tools already handle a missing-data case themselves by "
                "returning status='no_extracted_data', so there's no need to "
                "extraction-check ahead of them. Only pass force=True when a "
                "fresh extraction is genuinely wanted despite existing data "
                "(e.g. the source proceedings page has new papers since last "
                "time, or a scraping bug is being re-tested) — never set "
                "force=True automatically just because a request mentions "
                "summarizing or submitting. "
                "IMPORTANT: for OpenReview-hosted conferences (ICML, ICLR, "
                "and their oral/spotlight variants — resolve_conference_url "
                "returns mode='openreview_api' with a venue_id for these), "
                "pass venue_id instead of proceeding_url — that mode calls "
                "OpenReview's API directly with no scraping/browser involved "
                "at all, and uses skip_venue_keywords/include_only_venue_keywords "
                "instead of the track-keyword params below. For every other "
                "conference, pass proceeding_url and optionally filter which "
                "tracks get scraped by keyword."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "year": {"type": "string"},
                    "force": {
                        "type": "boolean",
                        "description": (
                            "Re-extract even if indian_papers_structured.json "
                            "already exists for this conference/year. Default "
                            "false. Only set true when the person has actually "
                            "asked for a fresh/re-run extraction, or explicitly "
                            "confirmed they want one after being told data "
                            "already exists — not as a default/safe choice."
                        ),
                    },
                    "proceeding_url": {
                        "type": "string",
                        "description": "For scraped-mode conferences only — omit when using venue_id.",
                    },
                    "venue_id": {
                        "type": "string",
                        "description": (
                            "For OpenReview-hosted conferences only, e.g. "
                            "'ICML.cc/2025/Conference'. Omit when using proceeding_url."
                        ),
                    },
                    "delay": {
                        "type": "integer",
                        "description": "Seconds to wait between papers. Default 10.",
                    },
                    "skip_track_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Scraped/grouped conferences only. Track/session "
                            "titles containing any of these (case-insensitive) "
                            "are excluded from scraping, e.g. ['workshop', 'tutorial']."
                        ),
                    },
                    "include_track_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Scraped/grouped conferences only. If given, ONLY tracks containing one of these are included.",
                    },
                    "skip_venue_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "venue_id/OpenReview mode only. Same idea as "
                            "skip_track_keywords but filters OpenReview venue "
                            "groups instead. Defaults to ['Workshop', 'Tutorial'] "
                            "if not given."
                        ),
                    },
                    "include_only_venue_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "venue_id/OpenReview mode only. If given, ONLY venue groups containing one of these are included.",
                    },
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_run_status",
            "description": (
                "Get current progress, results, and errors for a "
                "conference/year run, whether it's still running or finished."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "year": {"type": "string"},
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retry_errors",
            "description": (
                "Re-run only the papers that previously failed for a "
                "conference/year, in the background. No-ops cleanly if "
                "there's nothing to retry or no prior run is found."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "year": {"type": "string"},
                    "delay": {
                        "type": "integer",
                        "description": "Seconds to wait between papers. Default 10.",
                    },
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_runs",
            "description": (
                "List every EXTRACTION (scraping/classification) conference/"
                "year run THIS ORCHESTRATOR PROCESS has enqueued and has in "
                "memory — NOT a disk scan, and resets to empty every time "
                "sentry-api restarts (which happens automatically on every "
                "new commit via sentry-watcher, or manually), so it can "
                "under-report older completed work with no error or "
                "warning. Useful when the person gives a vague follow-up "
                "like 'retry the errors' without naming a conference — call "
                "this first to see which runs actually have errors. For "
                "'which conferences are already done/extracted/on disk?' "
                "or anything about what's actually persisted, use "
                "list_extracted_conferences instead — that one is the "
                "disk-authoritative answer. For IKDD form-filler/RPA "
                "submission runs, use list_rpa_runs instead — the two are "
                "tracked separately."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_extracted_conferences",
            "description": (
                "Read-only disk scan (data/final_output/*/*/"
                "indian_papers_structured.json) — never enqueues or affects "
                "anything. THE authoritative answer to 'which conferences "
                "have already been processed and are on disk?', 'what's "
                "already extracted?', or similar — independent of what "
                "this orchestrator process happens to remember (see "
                "list_runs's description for why that can under-report). "
                "Prefer this over list_runs whenever the question is about "
                "what's actually done/persisted rather than what this "
                "session has been tracking."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resolve_ikdd_form_metadata",
            "description": (
                "Resolve a conference name + year to the EXACT 'venue' and "
                "'month' dropdown text the IKDD submission form expects. "
                "Never guesses — returns resolved=false and asks for the "
                "exact text directly if this conference isn't on file, "
                "since a wrong dropdown value fails Selenium hard mid-run "
                "rather than cleanly upfront. Call this before "
                "initiate_form_filler if you don't already have venue/month "
                "from the person."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string", "description": "e.g. 'NeurIPS', 'IEEE-ICDM'."},
                    "year": {"type": "string", "description": "e.g. '2025'."},
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "initiate_form_filler",
            "description": (
                "Start the IKDD Selenium form-filler (RPA) for one "
                "conference/year in the background and return immediately — "
                "poll get_rpa_status afterwards rather than waiting here. "
                "Requires that run_pipeline has ALREADY completed for this "
                "conference/year (it reads data/final_output/<conference>/"
                "<year>/indian_papers_structured.json). Before submitting "
                "anything, this dedup-checks every candidate paper against "
                "IKDD's current New + Approved lists and skips anything "
                "already present — only genuinely new papers get submitted. "
                "If venue/month are omitted, they're looked up via "
                "resolve_ikdd_form_metadata; if that can't resolve them "
                "either, this returns status='needs_input' asking the "
                "person for the exact dropdown text instead of guessing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "year": {"type": "string"},
                    "venue": {
                        "type": "string",
                        "description": "Exact IKDD form dropdown text, e.g. 'ICDM'. Omit to auto-resolve via resolve_ikdd_form_metadata.",
                    },
                    "month": {
                        "type": "string",
                        "description": "Exact IKDD form dropdown text, e.g. 'Nov'. Omit to auto-resolve via resolve_ikdd_form_metadata.",
                    },
                    "form_url": {
                        "type": "string",
                        "description": "Override the default IKDD submission form URL. Omit unless the person gives a different one.",
                    },
                    "refresh_dedup_cache": {
                        "type": "boolean",
                        "description": "Re-scrape IKDD's New+Approved lists before checking (default true). Set false only to reuse a recently-refreshed local cache for speed.",
                    },
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_rpa_status",
            "description": (
                "Get current progress/results for an IKDD form-filler (RPA) "
                "run — submitted/skipped/failed counts — whether it's still "
                "running or finished. Also checks disk for this conference/"
                "year's data/final_output/.../indian_papers_structured.json "
                "independent of run history: if no RPA run has ever been "
                "started but that file exists, state comes back "
                "'ready_to_submit' (with extracted_candidates count) instead "
                "of a misleading 'not_started'. has_extracted_data/"
                "extracted_candidates are included alongside any tracked "
                "run's own state too. Separate from get_run_status, which "
                "covers extraction runs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "year": {"type": "string"},
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_rpa_runs",
            "description": (
                "List every IKDD form-filler (RPA) run this orchestrator "
                "session knows about, with current state — PLUS every "
                "conference/year on disk under data/final_output/ that has "
                "an indian_papers_structured.json but was never submitted "
                "in this session (state 'ready_to_submit', with an "
                "extracted_candidates count). Use this to discover what's "
                "available to submit, not just what's already been run. "
                "Separate from list_runs, which covers extraction runs."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_indian_authors",
            "description": (
                "Summarize the work of Indian-affiliated authors at a "
                "conference/year as a cited email body — e.g. 'summarize "
                "the works of the Indian authors in ICML 2025'. Requires "
                "that run_pipeline has ALREADY completed for this "
                "conference/year (reads data/final_output/<conference>/"
                "<year>/indian_papers_structured.json) — if it hasn't, this "
                "returns status='no_extracted_data' and extraction should "
                "be run first, NOT this tool. Fetches each paper's abstract "
                "(from OpenReview's API directly for OpenReview-hosted "
                "conferences, or by scraping otherwise) and writes a short "
                "plain-English summary of each one, with the paper title, "
                "Indian author names/institutions, and a link — the summary "
                "text itself is model-written but every citation detail "
                "(title/authors/institutions/link) comes straight from the "
                "already-verified extraction data, not from the summarizing "
                "model. Runs in the BACKGROUND and returns immediately — "
                "poll get_summary_status for progress and the final "
                "subject/body once done, the same pattern as run_pipeline/"
                "get_run_status.\n"
                "Guards against redundant re-generation the same way "
                "run_pipeline guards against redundant re-extraction: if "
                "data/final_output/<conference>/<year>/email_summary.json "
                "already exists, this returns status='already_summarized' "
                "(with the existing subject/body in 'result') INSTEAD of "
                "starting a new run — so it's always safe to call directly. "
                "Prefer calling check_existing_summary first when you just "
                "need to know whether a summary exists (it's a plain disk "
                "read, cheaper than this)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "year": {"type": "string"},
                    "refresh_cache": {
                        "type": "boolean",
                        "description": (
                            "Re-fetch every paper's abstract instead of reusing "
                            "the cached ones from a previous summary run for this "
                            "conference/year. Default false — abstracts don't "
                            "change once a paper is published, so there's "
                            "normally no reason to re-scrape."
                        ),
                    },
                    "force": {
                        "type": "boolean",
                        "description": (
                            "Regenerate even if an email_summary.json already "
                            "exists on disk for this conference/year. Default "
                            "false. Only set true if the person explicitly wants "
                            "a fresh summary regenerated despite one already "
                            "existing — never set this on your own initiative "
                            "just because status came back 'already_summarized'."
                        ),
                    },
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_existing_summary",
            "description": (
                "Read-only check for an already-generated email-summary on "
                "disk — never starts, queues, or affects anything, just "
                "reads data/final_output/. Call this BEFORE "
                "summarize_indian_authors whenever you're not already sure "
                "a summary exists, so you can hand back the cached result "
                "directly instead of regenerating it. Two modes:\n"
                "- conference AND year given: checks just that pair; "
                "exists=true includes the cached subject/paper_count/"
                "generated_at and the full result.\n"
                "- conference AND year both omitted: lists EVERY "
                "conference/year on disk that already has a summary — this "
                "is the direct answer to questions like 'which conferences "
                "have already been summarized?' or 'what summaries do we "
                "already have?' without generating anything."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {
                        "type": "string",
                        "description": "Omit along with year to list every already-summarized conference/year.",
                    },
                    "year": {
                        "type": "string",
                        "description": "Omit along with conference to list every already-summarized conference/year.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_summary_status",
            "description": (
                "Get progress/results for an email-summary run — whether "
                "it's still fetching abstracts, writing the summary, or "
                "done. Once state is 'completed', the result field has the "
                "full subject/body ready to hand back to the person (or "
                "pass to a 'send this' step) — read it from here rather "
                "than assuming success just because summarize_indian_authors "
                "returned 'queued'. Also checks disk independent of run "
                "history, the same way get_rpa_status does for form-filler "
                "runs: if no summary run has been started this session but "
                "email_summary.json already exists (from an earlier process) "
                "or indian_papers_structured.json exists but no summary has "
                "been generated yet, state comes back 'completed' or "
                "'ready_to_summarize' respectively instead of a misleading "
                "'not_started'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "year": {"type": "string"},
                },
                "required": ["conference", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_summary_runs",
            "description": (
                "List every email-summary run this orchestrator session "
                "knows about, with current state — PLUS every conference/"
                "year on disk under data/final_output/ that has an "
                "indian_papers_structured.json but no summary generated yet "
                "in this session (state 'ready_to_summarize'). Use this for "
                "a vague 'summarize what we've got' request with no "
                "conference named, the same way list_runs/list_rpa_runs "
                "resolve vague follow-ups for their own steps."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_indian_affiliations",
            "description": (
                "Fine-tuned Laya re-check of every paper's "
                "'has Indian-affiliated authors' claim for a conference/year "
                "— e.g. 'check ICML 2025 for false positives before we "
                "submit'. Requires run_pipeline to have already completed "
                "(reads indian_papers_structured.json); returns "
                "status='no_extracted_data' if it hasn't. Re-classifies each "
                "claimed author's own affiliation string independently "
                "against the production affiliation checkpoint — any paper "
                "where a claimed author's affiliation doesn't independently "
                "re-confirm as Indian gets written to need_human_review.json with the "
                "specific reason, and is NOT auto-submitted. "
                "initiate_form_filler already runs this gate internally "
                "before it ever opens a browser — call this tool separately "
                "only to PREVIEW what would be flagged, without starting an "
                "actual submission run."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conference": {"type": "string"},
                    "year": {"type": "string"},
                },
                "required": ["conference", "year"],
            },
        },
    },
]
