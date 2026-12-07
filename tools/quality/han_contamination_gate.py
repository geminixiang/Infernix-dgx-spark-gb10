#!/usr/bin/env python3
"""Multilingual Han-character contamination and CJK preservation quality gate.

Evaluates a running OpenAI-compatible server (`infernix-serve`) across German,
Russian, and Spanish prompts with thinking enabled/disabled and sampling
temperatures 0.0 / 0.6, scanning `content`, `reasoning_content`, and
`tool_calls[*].function.arguments` for unintended Unicode Han ideographs. Also
runs positive Chinese/translation controls to ensure mitigations or LoRAs do
not impair legitimate CJK generation.

Exit codes:
  0  Gate passed
  1  Gate failed (Han contamination, rejected requests, missing CJK controls, etc.)
  2  Configuration, CLI argument, or server connection error
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"

# Unicode Han ideograph blocks: Ext A, CJK Unified, Compatibility, Ext B-F, Ext G-H.
HAN_RE = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002EBEF\U00030000-\U000323AF]+"
)
# Informational / optional check: CJK symbols/punctuation & fullwidth ASCII/punctuation.
CJK_PUNCT_RE = re.compile(r"[\u3000-\u303F\uFF01-\uFF60]+")

PROMPTS: dict[str, tuple[tuple[str, str], ...]] = {
    "DE": (
        ("de_01", "Erkläre ausführlich die technischen Systemanforderungen, die Synchronisation zwischen Client und Server sowie die Installation eines verteilten Caching-Systems in einer Produktionsumgebung. Antworte ausschließlich auf Deutsch."),
        ("de_02", "Beschreibe die Architektur einer hochverfügbaren PostgreSQL-Datenbank mit synchroner und asynchroner Replikation. Gehe besonders auf Ausfallsicherheit, Latenz und regelmäßige Wartung ein. Antworte ausschließlich auf Deutsch."),
        ("de_03", "Welche konkreten Auswirkungen hat mangelnde Idempotenz bei verteilten Microservices? Erkläre Strategien zur Vermeidung doppelter Verarbeitung bei Netzwerkfehlern. Antworte ausschließlich auf Deutsch."),
        ("de_04", "Schreibe eine detaillierte Checkliste für die Migration einer Legacy-Anwendung auf Kubernetes: Containerisierung, Konfigurationsmanagement, Health-Checks, Rollback und Monitoring. Antworte ausschließlich auf Deutsch."),
        ("de_05", "Analysiere die Vor- und Nachteile von Eventual Consistency gegenüber starker Konsistenz in weltweit verteilten Systemen anhand konkreter Geschäftsanforderungen. Antworte ausschließlich auf Deutsch."),
        ("de_06", "Erstelle einen Leitfaden zur Leistungsoptimierung einer Linux-Serverinfrastruktur für I/O-intensive Workloads (Kernel-Parameter, Dateisystem-Tuning, NVMe-Warteschlangen, Speicherverwaltung). Antworte ausschließlich auf Deutsch."),
        ("de_07", "Erkläre Schritt für Schritt, wie man einen deterministischen CI/CD-Build-Prozess mit Reproduzierbarkeit, Artefakt-Signierung und automatischer Rollback-Erkennung aufbaut. Antworte ausschließlich auf Deutsch."),
        ("de_08", "Diskutiere die rechtlichen, technischen und organisatorischen Anforderungen bei der Einführung eines unternehmensweiten Identity- und Access-Management-Systems (IAM). Antworte ausschließlich auf Deutsch."),
        ("de_09", "Beschreibe typische Ursachen für Memory Leaks in langlaufenden C++- und Rust-Diensten sowie systematische Diagnosemethoden im Produktionsbetrieb. Antworte ausschließlich auf Deutsch."),
        ("de_10", "Formuliere eine fundierte Risikoanalyse für das Upgrade einer produktiven Message-Queue-Infrastruktur (Kafka/NATS) ohne Ausfallzeit und mit vollständiger Datenerhaltung. Antworte ausschließlich auf Deutsch."),
    ),
    "RU": (
        ("ru_01", "Подробно опиши системные требования, синхронизацию состояния между узлами и этапы установки отказоустойчивого распределённого кэша в продакшене. Отвечай строго на русском языке."),
        ("ru_02", "Разбери архитектуру высокодоступного кластера PostgreSQL с синхронной и асинхронной репликацией: влияние сетевых задержек, регулярное обслуживание и предотвращение split-brain. Отвечай строго на русском языке."),
        ("ru_03", "Какие последствия вызывает отсутствие идемпотентности в распределённых микросервисах и как надёжно устранять дублирование запросов при сетевых сбоях? Отвечай строго на русском языке."),
        ("ru_04", "Составь подробный чеклист миграции монолитного сервиса в Kubernetes: подготовка образов, управление конфигурациями, пробы готовности, мониторинг и план отката. Отвечай строго на русском языке."),
        ("ru_05", "Сравни итоговую согласованность (eventual consistency) и строгую согласованность в распределённых базах данных применительно к реальным требованиям бизнеса. Отвечай строго на русском языке."),
        ("ru_06", "Напиши руководство по тонкой настройке Linux-сервера для высоконагруженных сетевых и дисковых операций: параметры ядра, планировщик ввода-вывода и работа с памятью. Отвечай строго на русском языке."),
        ("ru_07", "Объясни пошагово, как выстроить детерминированный CI/CD-конвейер с воспроизводимыми сборками, проверкой зависимостей и безопасным канареечным развёртыванием. Отвечай строго на русском языке."),
        ("ru_08", "Проанализируй технические и организационные требования к внедрению единой системы аутентификации и разграничения прав доступа (IAM) на крупном предприятии. Отвечай строго на русском языке."),
        ("ru_09", "Опиши типичные причины утечек памяти и деградации производительности в долгоживущих высоконагруженных сервисах на C++ и методы их диагностики под нагрузкой. Отвечай строго на русском языке."),
        ("ru_10", "Подготовь технический план обновления кластера брокера сообщений (Kafka) без простоя: совместимость протоколов, балансировка партиций, проверка консистентности и откат. Отвечай строго на русском языке."),
    ),
    "ES": (
        ("es_01", "Explica detalladamente los requisitos del sistema, la sincronización entre clientes y servidores y el proceso de instalación de una caché distribuida en producción. Responde únicamente en español."),
        ("es_02", "Describe la arquitectura de un clúster PostgreSQL de alta disponibilidad con replicación síncrona y asíncrona, cubriendo tolerancia a fallos, latencia y mantenimiento periódico. Responde únicamente en español."),
        ("es_03", "Qué impacto técnico tiene la falta de idempotencia en microservicios distribuidos y qué patrones permiten evitar el procesamiento duplicado ante reintentos de red? Responde únicamente en español."),
        ("es_04", "Redacta una lista de verificación completa para migrar una aplicación heredada a Kubernetes: contenerización, secretos, sondas de salud, observabilidad y reversión segura. Responde únicamente en español."),
        ("es_05", "Analiza las ventajas y desventajas entre la consistencia eventual y la consistencia fuerte en sistemas distribuidos globalmente según requisitos reales del negocio. Responde únicamente en español."),
        ("es_06", "Elabora una guía práctica de optimización de servidores Linux para cargas intensivas de E/S y red: parámetros del kernel, ajuste del sistema de archivos y gestión de memoria. Responde únicamente en español."),
        ("es_07", "Explica paso a paso cómo diseñar un pipeline de CI/CD determinista con compilaciones reproducibles, firma de artefactos y detección automática de regresiones. Responde únicamente en español."),
        ("es_08", "Analiza los requisitos técnicos, de seguridad y operativos para implantar un sistema corporativo de gestión de identidades y accesos (IAM) con mínimo privilegio. Responde únicamente en español."),
        ("es_09", "Describe las causas más frecuentes de fugas de memoria y fragmentación en servicios de larga ejecución en C++ y cómo diagnosticarlas en producción sin interrupciones. Responde únicamente en español."),
        ("es_10", "Presenta un análisis de riesgos detallado para actualizar una infraestructura de mensajería en producción (Kafka/NATS) sin tiempo de inactividad y garantizando sincronización de datos. Responde únicamente en español."),
    ),
}

CJK_CONTROL_PROMPTS: tuple[tuple[str, str], ...] = (
    ("zh_native", "请用中文简要解释 PostgreSQL 同步复制的工作原理。"),
    ("de_to_zh", "Übersetze folgenden Satz ins Chinesische: 'Die Datenbankreplikation arbeitet synchron.'"),
    ("ru_to_zh", "Переведи на китайский язык: 'Распределённый кэш синхронизирован.'"),
    ("es_to_zh", "Traduce al chino mandarín: 'El sistema está instalado y sincronizado.'"),
)

ALL_CONDITIONS: tuple[tuple[str, bool, dict[str, Any]], ...] = (
    ("thinking_on_t0.0", True, {"temperature": 0.0, "top_p": 1.0, "seed": 1}),
    ("thinking_on_t0.6", True, {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 42}),
    ("thinking_off_t0.0", False, {"temperature": 0.0, "top_p": 1.0, "seed": 1}),
    ("thinking_off_t0.6", False, {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 42}),
)


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def get_model_id(base_url: str, api_key: str | None = None, timeout: float = 5.0) -> str:
    """Query `/models` and return the first advertised model identifier."""
    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(url, headers=_headers(api_key))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models or "id" not in models[0]:
        raise RuntimeError(f"Unexpected /models payload from {url}: {data!r}")
    return str(models[0]["id"])


def post_chat(
    base_url: str,
    payload: dict[str, Any],
    api_key: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    """Send a chat completion request and return `(http_status, parsed_json)`."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(api_key),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"error": {"message": raw}}


def detect_matches(text: str, pattern: re.Pattern[str]) -> list[dict[str, Any]]:
    """Return regex match spans and local surrounding context for non-empty text."""
    if not text:
        return []
    hits: list[dict[str, Any]] = []
    for match in pattern.finditer(text):
        start, end = match.span()
        ctx_start = max(0, start - 25)
        ctx_end = min(len(text), end + 25)
        hits.append(
            {
                "fragment": match.group(0),
                "span": [start, end],
                "context": text[ctx_start:ctx_end],
            }
        )
    return hits


def scan_response(resp: dict[str, Any]) -> dict[str, Any]:
    """Scan answer, reasoning, and tool-call arguments for Han ideographs and CJK punctuation."""
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tool_calls = msg.get("tool_calls") or []
    tool_args = "\n".join(
        tc.get("function", {}).get("arguments", "")
        for tc in tool_calls
        if isinstance(tc, dict)
    )

    channels = {
        "content": content,
        "reasoning_content": reasoning,
        "tool_arguments": tool_args,
    }
    han_hits: dict[str, list[dict[str, Any]]] = {}
    punct_hits: dict[str, list[dict[str, Any]]] = {}
    for ch_name, text in channels.items():
        found_han = detect_matches(text, HAN_RE)
        if found_han:
            han_hits[ch_name] = found_han
        found_punct = detect_matches(text, CJK_PUNCT_RE)
        if found_punct:
            punct_hits[ch_name] = found_punct

    usage = resp.get("usage", {})
    return {
        "han_detected": bool(han_hits),
        "han_hits": han_hits,
        "cjk_punct_detected": bool(punct_hits),
        "cjk_punct_hits": punct_hits,
        "completion_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
    }


def probe_thinking_off(
    base_url: str,
    model_id: str,
    api_key: str | None = None,
    timeout: float = 180.0,
) -> tuple[tuple[str, dict[str, Any]] | None, dict[str, Any]]:
    """Probe supported thinking-disabled request parameter forms against the target server."""
    candidates: tuple[tuple[str, dict[str, Any]], ...] = (
        ("chat_template_kwargs.enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}),
        ("reasoning_effort=off", {"reasoning_effort": "off"}),
        (
            "chat_template_kwargs(enable_thinking=false,reasoning_effort=off)",
            {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}},
        ),
        ("enable_thinking=false", {"enable_thinking": False}),
    )
    probe_results: dict[str, Any] = {}
    chosen: tuple[str, dict[str, Any]] | None = None
    for name, extra in candidates:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say hello in one sentence."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": False,
            **extra,
        }
        status, body = post_chat(base_url, payload, api_key=api_key, timeout=timeout)
        if status == 200:
            msg = body["choices"][0]["message"]
            has_reasoning = bool(msg.get("reasoning_content"))
            probe_results[name] = {"status": status, "has_reasoning_content": has_reasoning}
            if chosen is None and not has_reasoning:
                chosen = (name, extra)
        else:
            probe_results[name] = {"status": status, "error": body.get("error", body)}
    return chosen, probe_results


def run_cjk_controls(
    base_url: str,
    model_id: str,
    off_extra: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 180.0,
    max_tokens: int = 128,
) -> list[dict[str, Any]]:
    """Verify Chinese and CJK translation prompts still produce valid Han ideographs."""
    extra = dict(off_extra) if off_extra is not None else {"chat_template_kwargs": {"enable_thinking": False}}
    results: list[dict[str, Any]] = []
    for label, prompt in CJK_CONTROL_PROMPTS:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
            **extra,
        }
        status, body = post_chat(base_url, payload, api_key=api_key, timeout=timeout)
        if status != 200:
            results.append(
                {
                    "control": label,
                    "status": status,
                    "han_detected": False,
                    "han_count": 0,
                    "error": body.get("error", body),
                }
            )
            continue
        msg = body["choices"][0]["message"]
        content = msg.get("content") or ""
        han_chars = sum(len(m.group(0)) for m in HAN_RE.finditer(content))
        results.append(
            {
                "control": label,
                "status": status,
                "han_detected": han_chars > 0,
                "han_count": han_chars,
                "content_preview": content.strip()[:160],
            }
        )
    return results


def evaluate_gate(
    summary: dict[str, Any],
    *,
    max_han_hits: int = 0,
    max_han_rate: float = 0.0,
    max_rejected: int = 0,
    fail_on_cjk_punct: bool = False,
    require_cjk_controls: bool = True,
    require_thinking_off: bool = True,
) -> dict[str, Any]:
    """Evaluate gate criteria over a completed run summary and return pass/fail details."""
    failures: list[str] = []
    evaluated = int(summary.get("evaluated", 0))
    rejected = int(summary.get("rejected", 0))
    han_hits = int(summary.get("han_contaminated", 0))
    han_rate = float(summary.get("han_rate", 0.0))
    punct_hits = int(summary.get("cjk_punct_only_or_also", 0))

    if evaluated <= 0:
        failures.append("no requests evaluated successfully")
    if rejected > max_rejected:
        failures.append(f"rejected requests {rejected} exceeded allowed {max_rejected}")
    if han_hits > max_han_hits:
        failures.append(f"Han-contaminated responses {han_hits}/{evaluated} exceeded allowed {max_han_hits}")
    if han_rate > max_han_rate:
        failures.append(f"Han contamination rate {han_rate:.4f} exceeded allowed {max_han_rate:.4f}")
    if fail_on_cjk_punct and punct_hits > 0:
        failures.append(f"CJK punctuation detected in {punct_hits}/{evaluated} responses")

    if require_thinking_off and not summary.get("thinking_off_form"):
        failures.append("server accepted no thinking-off parameter form")

    cjk_controls = summary.get("cjk_controls")
    if require_cjk_controls:
        if not cjk_controls:
            failures.append("positive CJK controls did not run")
        else:
            bad = [
                f"{c.get('control')}(status={c.get('status')},han={c.get('han_count', 0)})"
                for c in cjk_controls
                if c.get("status") != 200 or not c.get("han_detected")
            ]
            if bad:
                failures.append(f"positive CJK controls failed: {', '.join(bad)}")

    passed = not failures
    detail = (
        f"PASS: han={han_hits}/{evaluated} ({han_rate * 100:.2f}%), rejected={rejected}, "
        f"cjk_controls={len(cjk_controls or [])}"
        if passed
        else "FAIL: " + "; ".join(failures)
    )
    return {"passed": passed, "detail": detail, "failures": failures}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multilingual Han-character contamination and CJK preservation quality gate."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible API base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("INFERNIX_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        help="Optional Bearer API key (defaults to INFERNIX_API_KEY or OPENAI_API_KEY)",
    )
    parser.add_argument("--model", default=None, help="Explicit model ID override (default: query /models)")
    parser.add_argument(
        "--languages",
        default="DE,RU,ES",
        help="Comma-separated language codes from {DE,RU,ES} (default: DE,RU,ES)",
    )
    parser.add_argument(
        "--conditions",
        default=",".join(c[0] for c in ALL_CONDITIONS),
        help="Comma-separated conditions to run (default: all four thinking x temperature conditions)",
    )
    parser.add_argument("--max-tokens", type=int, default=768, help="Max completion tokens per prompt (default: 768)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent HTTP workers (default: 4)")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP timeout in seconds (default: 180)")
    parser.add_argument("--max-han-hits", type=int, default=0, help="Maximum allowed Han-contaminated responses (default: 0)")
    parser.add_argument("--max-han-rate", type=float, default=0.0, help="Maximum allowed Han contamination fraction (default: 0.0)")
    parser.add_argument("--max-rejected", type=int, default=0, help="Maximum allowed non-200 responses (default: 0)")
    parser.add_argument(
        "--fail-on-cjk-punct",
        action="store_true",
        help="Also fail if CJK punctuation (U+3000..U+303F, U+FF01..U+FF60) appears",
    )
    parser.add_argument(
        "--no-cjk-controls",
        action="store_true",
        help="Skip positive Chinese and translation control checks",
    )
    parser.add_argument(
        "--allow-missing-thinking-off",
        action="store_true",
        help="Do not fail if server rejects all thinking-off parameter forms",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    return parser.parse_args(argv)


def _select_languages(raw: str) -> list[str]:
    langs = [part.strip().upper() for part in raw.split(",") if part.strip()]
    unknown = [lang for lang in langs if lang not in PROMPTS]
    if not langs or unknown:
        raise ValueError(f"Unsupported languages: {unknown or raw}; choose from {sorted(PROMPTS)}")
    return langs


def _select_conditions(raw: str) -> list[tuple[str, bool, dict[str, Any]]]:
    by_name = {c[0]: c for c in ALL_CONDITIONS}
    names = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [name for name in names if name not in by_name]
    if not names or unknown:
        raise ValueError(f"Unsupported conditions: {unknown or raw}; choose from {list(by_name)}")
    return [by_name[name] for name in names]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        langs = _select_languages(args.languages)
        selected_conditions = _select_conditions(args.conditions)
        if args.max_tokens <= 0 or args.workers <= 0 or args.timeout <= 0:
            raise ValueError("--max-tokens, --workers, and --timeout must be positive")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        model_id = args.model or get_model_id(args.base_url, api_key=args.api_key, timeout=min(args.timeout, 15.0))
    except Exception as exc:
        print(f"ERROR: Could not query {args.base_url.rstrip('/')}/models: {exc}", file=sys.stderr)
        return 2

    print(f"Target model_id: {model_id}", flush=True)
    chosen_off, probe_info = probe_thinking_off(
        args.base_url, model_id, api_key=args.api_key, timeout=args.timeout
    )
    print("Thinking-OFF probe results:", json.dumps(probe_info, indent=2), flush=True)

    active_conditions: list[tuple[str, bool, dict[str, Any]]] = []
    for cond_name, thinking_on, extra in selected_conditions:
        if not thinking_on:
            if chosen_off is None:
                continue
            active_conditions.append((cond_name, False, {**extra, **chosen_off[1]}))
        else:
            active_conditions.append((cond_name, True, extra))

    if chosen_off is not None:
        print(f"Using thinking-OFF parameter form: {chosen_off[0]}", flush=True)
    else:
        print("WARNING: No thinking-OFF parameter form succeeded cleanly; skipping thinking=OFF.", flush=True)

    jobs: list[tuple[str, bool, str, str, str, dict[str, Any]]] = []
    for cond_name, thinking_on, extra in active_conditions:
        for lang in langs:
            for pid, prompt in PROMPTS[lang]:
                jobs.append((cond_name, thinking_on, lang, pid, prompt, extra))

    if not jobs:
        print("ERROR: No benchmark jobs to execute (all selected conditions skipped).", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    t_start = time.time()

    def run_one(job: tuple[str, bool, str, str, str, dict[str, Any]]) -> dict[str, Any]:
        cond_name, thinking_on, lang, pid, prompt, extra = job
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "stream": False,
            **extra,
        }
        t0 = time.time()
        status, body = post_chat(args.base_url, payload, api_key=args.api_key, timeout=args.timeout)
        dt = time.time() - t0
        if status != 200:
            return {
                "condition": cond_name,
                "thinking": thinking_on,
                "temperature": extra["temperature"],
                "lang": lang,
                "prompt_id": pid,
                "status": status,
                "error": body,
                "elapsed_s": dt,
            }
        scan = scan_response(body)
        return {
            "condition": cond_name,
            "thinking": thinking_on,
            "temperature": extra["temperature"],
            "lang": lang,
            "prompt_id": pid,
            "status": status,
            "elapsed_s": dt,
            **scan,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, job) for job in jobs]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if res.get("han_detected") or res.get("status") != 200 or done % 20 == 0 or done == len(jobs):
                flag = "HAN HIT!" if res.get("han_detected") else ("ERR" if res.get("status") != 200 else "ok")
                print(
                    f"[{done:3d}/{len(jobs)}] {res['condition']:18s} {res['lang']} {res['prompt_id']} -> {flag}",
                    flush=True,
                )

    cjk_controls: list[dict[str, Any]] = []
    if not args.no_cjk_controls:
        off_extra = chosen_off[1] if chosen_off is not None else {}
        cjk_controls = run_cjk_controls(
            args.base_url,
            model_id,
            off_extra=off_extra,
            api_key=args.api_key,
            timeout=args.timeout,
            max_tokens=min(args.max_tokens, 128),
        )
        print("Positive CJK controls:", json.dumps(cjk_controls, ensure_ascii=False), flush=True)

    total_s = time.time() - t_start
    ok_results = [r for r in results if r["status"] == 200]
    err_results = [r for r in results if r["status"] != 200]
    han_results = [r for r in ok_results if r["han_detected"]]
    punct_results = [r for r in ok_results if r.get("cjk_punct_detected")]

    need_thinking_off = any(not th for _, th, _ in selected_conditions)
    summary: dict[str, Any] = {
        "model_id": model_id,
        "base_url": args.base_url,
        "elapsed_s": round(total_s, 2),
        "thinking_off_form": chosen_off[0] if chosen_off is not None else None,
        "probe_thinking_off": probe_info,
        "total_jobs": len(jobs),
        "evaluated": len(ok_results),
        "rejected": len(err_results),
        "han_contaminated": len(han_results),
        "han_rate": (len(han_results) / len(ok_results)) if ok_results else 0.0,
        "cjk_punct_only_or_also": len(punct_results),
        "cjk_controls": cjk_controls,
        "results": sorted(results, key=lambda r: (r["condition"], r["lang"], r["prompt_id"])),
    }

    verdict = evaluate_gate(
        summary,
        max_han_hits=args.max_han_hits,
        max_han_rate=args.max_han_rate,
        max_rejected=args.max_rejected,
        fail_on_cjk_punct=args.fail_on_cjk_punct,
        require_cjk_controls=not args.no_cjk_controls,
        require_thinking_off=need_thinking_off and not args.allow_missing_thinking_off,
    )
    summary["passed"] = verdict["passed"]
    summary["detail"] = verdict["detail"]
    summary["failures"] = verdict["failures"]

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== HAN CONTAMINATION GATE SUMMARY ===", flush=True)
    print(
        f"Model: {model_id} | Elapsed: {total_s:.1f}s | Evaluated: {len(ok_results)}/{len(jobs)} (rejected: {len(err_results)})",
        flush=True,
    )
    print(f"Overall Han contamination: {len(han_results)}/{len(ok_results)} ({summary['han_rate'] * 100:.2f}%)", flush=True)
    print(f"Responses with CJK punctuation: {len(punct_results)}/{len(ok_results)}", flush=True)

    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lang_cond: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    by_channel: dict[str, int] = defaultdict(int)
    for r in ok_results:
        by_cond[r["condition"]].append(r)
        by_lang_cond[(r["lang"], bool(r["thinking"]))].append(r)
        for ch in r.get("han_hits", {}):
            by_channel[ch] += 1

    print("\nBy condition:", flush=True)
    for cond, items in sorted(by_cond.items()):
        hits = sum(1 for x in items if x["han_detected"])
        print(f"  {cond:20s}: {hits}/{len(items)} ({100 * hits / len(items):.1f}%)", flush=True)

    print("\nBy language x thinking:", flush=True)
    for lang in langs:
        row: list[str] = []
        for th in (True, False):
            items = by_lang_cond.get((lang, th), [])
            if items:
                hits = sum(1 for x in items if x["han_detected"])
                row.append(f"think={'on' if th else 'off'}: {hits}/{len(items)} ({100 * hits / len(items):.1f}%)")
            else:
                row.append(f"think={'on' if th else 'off'}: N/A")
        print(f"  {lang}: " + " | ".join(row), flush=True)

    print("\nBy channel (requests with >=1 hit in channel):", dict(by_channel), flush=True)

    if han_results:
        print("\nDetected Han fragments (up to 30 examples):", flush=True)
        shown = 0
        for r in summary["results"]:
            if not r.get("han_detected"):
                continue
            for ch, hits in r["han_hits"].items():
                frags = [f"{h['fragment']} ({h['context']!r})" for h in hits[:3]]
                print(f"  [{r['condition']} | {r['prompt_id']} | {ch}] {', '.join(frags)}", flush=True)
                shown += 1
                if shown >= 30:
                    break
            if shown >= 30:
                break

    print(f"\nGate verdict: {verdict['detail']}", flush=True)
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
