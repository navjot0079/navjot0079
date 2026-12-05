"""Fetch live GitHub profile and featured repository statistics for README assets."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_USERNAME = "navjot0079"
LANDMARK_REPO_NAMES = ["ScaleNest", "ResumeAI", "Wordle", "Eventify"]

# Verified tech stacks per Landmark repository (icon_key_or_None, label)
LANDMARK_TECH_STACKS: dict[str, list[tuple[str | None, str]]] = {
    "ScaleNest": [
        ("react", "React"),
        ("nodejs", "Node.js"),
        ("express", "Express.js"),
        ("postgres", "PostgreSQL"),
        ("redis", "Redis"),
        (None, "Socket.IO"),
        ("tailwind", "Tailwind CSS"),
    ],
    "ResumeAI": [
        ("react", "React"),
        ("python", "Python"),
        (None, "FastAPI"),
        (None, "Gemini API"),
        ("postgres", "PostgreSQL"),
        (None, "JWT"),
    ],
    "Wordle": [
        ("nextjs", "Next.js"),
        ("react", "React"),
        ("ts", "TypeScript"),
        ("tailwind", "Tailwind CSS"),
    ],
    "Eventify": [
        ("react", "React"),
        ("nodejs", "Node.js"),
        ("express", "Express.js"),
        ("mongodb", "MongoDB"),
        (None, "Socket.IO"),
        ("tailwind", "Tailwind CSS"),
    ],
}
ROOT_DIR = Path(__file__).resolve().parent.parent
STATS_PATH = ROOT_DIR / "data" / "stats.json"


def _github_request(url: str, token: str | None = None, method: str = "GET", body: bytes | None = None) -> Any:
    headers = {
        "User-Agent": "navjot0079-profile-updater",
        "Accept": "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def _fetch_all_repos(username: str, token: str | None) -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []
    page = 1
    while True:
        url = f"https://api.github.com/users/{username}/repos?type=owner&per_page=100&page={page}"
        batch = _github_request(url, token=token)
        if not batch:
            break
        repos.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return repos


def _fetch_contributions_graphql(username: str, token: str) -> int | None:
    query = """
    query($login: String!) {
      user(login: $login) {
        contributionsCollection {
          contributionCalendar {
            totalContributions
          }
        }
      }
    }
    """
    payload = json.dumps({"query": query, "variables": {"login": username}}).encode("utf-8")
    try:
        data = _github_request("https://api.github.com/graphql", token=token, method="POST", body=payload)
        total = (
            data.get("data", {})
            .get("user", {})
            .get("contributionsCollection", {})
            .get("contributionCalendar", {})
            .get("totalContributions")
        )
        return int(total) if total is not None else None
    except Exception as exc:
        print(f"[warn] GraphQL contributions query failed: {exc}", file=sys.stderr)
        return None


def _fetch_contributions_public_page(username: str) -> int | None:
    url = f"https://github.com/users/{username}/contributions"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; navjot0079-profile-updater)",
            "Accept": "text/html",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        match = re.search(r"([\d,]+)\s+contributions?\s+in\s+the\s+last\s+year", html, re.IGNORECASE)
        if match:
            return int(match.group(1).replace(",", ""))
    except Exception as exc:
        print(f"[warn] Public contributions page fallback failed: {exc}", file=sys.stderr)
    return None


def _format_relative_time(iso_timestamp: str | None) -> str:
    if not iso_timestamp:
        return "recently"
    try:
        dt = datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        days = max(0, (now - dt).days)
        if days == 0:
            return "today"
        if days < 30:
            return f"{days}d ago"
        months = days // 30
        if months < 12:
            return f"{months}mo ago"
        years = days // 365
        return f"{years}y ago"
    except ValueError:
        return "recently"


def fetch_github_stats(username: str = DEFAULT_USERNAME) -> dict[str, Any]:
    token = os.environ.get("GH_STATS_TOKEN") or os.environ.get("GITHUB_TOKEN")

    user_data = _github_request(f"https://api.github.com/users/{username}", token=token)
    repos = _fetch_all_repos(username, token=token)

    total_stars = sum(int(r.get("stargazers_count", 0)) for r in repos)
    total_forks = sum(int(r.get("forks_count", 0)) for r in repos)

    lang_counts: Counter[str] = Counter()
    repo_by_name: dict[str, dict[str, Any]] = {}
    for repo in repos:
        repo_by_name[repo.get("name", "")] = repo
        if repo.get("fork"):
            continue
        lang = repo.get("language")
        if lang:
            lang_counts[lang] += 1

    total_lang_repos = sum(lang_counts.values()) or 1
    top_languages = [
        {
            "name": lang,
            "repos": count,
            "percent": round((count / total_lang_repos) * 100, 1),
        }
        for lang, count in lang_counts.most_common(6)
    ]

    def _extract_repo_cards(names: list[str]) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        for name in names:
            repo = repo_by_name.get(name)
            if not repo:
                continue
            topics = list(repo.get("topics") or [])
            if not topics and repo.get("language"):
                topics = [repo["language"].lower()]
            homepage = (repo.get("homepage") or "").strip()
            cards.append(
                {
                    "name": repo["name"],
                    "slug": repo["name"].lower().replace("_", "-"),
                    "description": (repo.get("description") or "").strip(),
                    "url": repo["html_url"],
                    "homepage": homepage or None,
                    "stars": int(repo.get("stargazers_count", 0)),
                    "language": repo.get("language") or "Code",
                    "topics": topics[:3],
                    "tech_stack": [
                        {"icon": ico, "name": label}
                        for ico, label in LANDMARK_TECH_STACKS.get(repo["name"], [])
                    ],
                    "pushed_at": repo.get("pushed_at"),
                    "updated_label": f"updated {_format_relative_time(repo.get('pushed_at'))}",
                }
            )
        return cards

    featured_projects = _extract_repo_cards(LANDMARK_REPO_NAMES)

    contributions: int | None = None
    contributions_source = "unavailable"
    if token:
        contributions = _fetch_contributions_graphql(username, token)
        if contributions is not None:
            contributions_source = "graphql"

    if contributions is None:
        contributions = _fetch_contributions_public_page(username)
        if contributions is not None:
            contributions_source = "github_contributions_page"

    if contributions is None and STATS_PATH.exists():
        try:
            prev = json.loads(STATS_PATH.read_text(encoding="utf-8"))
            if isinstance(prev.get("contributions"), int):
                contributions = prev["contributions"]
                contributions_source = "cached"
        except Exception:
            pass

    return {
        "username": username,
        "repositories": int(user_data.get("public_repos", len(repos))),
        "stars": total_stars,
        "forks": total_forks,
        "contributions": contributions,
        "contributions_source": contributions_source,
        "followers": int(user_data.get("followers", 0)),
        "following": int(user_data.get("following", 0)),
        "top_languages": top_languages,
        "featured_projects": featured_projects,
        "updated_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }


def stats_meaningfully_changed(old: dict[str, Any] | None, new: dict[str, Any]) -> bool:
    if old is None:
        return True
    keys = [
        "username",
        "repositories",
        "stars",
        "forks",
        "contributions",
        "followers",
        "top_languages",
        "featured_projects",
    ]
    return any(old.get(k) != new.get(k) for k in keys)


def main() -> int:
    username = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_USERNAME
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)

    old_stats: dict[str, Any] | None = None
    if STATS_PATH.exists():
        try:
            old_stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except Exception:
            old_stats = None

    try:
        new_stats = fetch_github_stats(username)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[error] Failed to fetch GitHub stats: {exc}", file=sys.stderr)
        return 1

    if stats_meaningfully_changed(old_stats, new_stats):
        STATS_PATH.write_text(json.dumps(new_stats, indent=2) + "\n", encoding="utf-8")
        print(
            f"Updated {STATS_PATH}: repos={new_stats['repositories']}, stars={new_stats['stars']}, "
            f"contributions={new_stats['contributions']}, followers={new_stats['followers']}, "
            f"featured={len(new_stats['featured_projects'])}"
        )
    else:
        print("No meaningful changes in GitHub stats; keeping existing stats.json untouched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
