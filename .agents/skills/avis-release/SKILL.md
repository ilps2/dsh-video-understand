---
name: avis-release
description: Maintain and verify a new AVIS / dsh-video-understand release end to end, including versioning, regression tests, GitHub, npm trusted publishing, GitHub Releases, DSH community plugin listings and post-release synchronization. Use whenever this repository is being updated for publication or a published release needs its surrounding metadata synchronized.
---

# AVIS release & market synchronization

This is a maintainer-only skill for `ilps2/dsh-video-understand`. It is not a runtime DSH plugin or a new product dependency.

## 1. Resolve scope and release target

- Read the current main branch, open PRs and exact candidate commit, `package.json`, `README.md`, `CHANGELOG.md`, `.github/workflows/publish.yml`, npm latest and latest GitHub Release before making changes. Do not hard-code the current version.
- A feature branch, experimental benchmark, docs-only update or unmerged PR is not a new public release. Prepare and test it; do not publish or increment the version simply because files changed.
- When the maintainer authorizes a formal release, perform the entire checklist below, including market verification. If only metadata changed, synchronize it without publishing a redundant npm version.
- Use an existing trusted publisher and configured GitHub Actions secrets. Never expose, commit, request in chat, print, or copy secret values. New paid model experiments require a separately approved budget; release validation is not unlimited paid testing.

## 2. Release gate

- Keep DynamicVideoBench bundled in GitHub and npm (no generated video, private answers or seed). The standard CI must pass the offline generator, anti-guessing scorer, public CLI and package allowlist checks. Every change affecting visual algorithms must run the complete 50-clip/92-question fresh-seed A/B gate with a separately approved budget, not only fixed unit tests or the quick 12-clip smoke test. Compare exact pinned source SHAs; when scope changes, document held-out real-video evidence too. Test the user-facing npm benchmark entry point and do not claim a new score for maintenance-only releases.
- Preserve AVIS's design goal: use image-capable models with lightweight local video indexing and time-aware visual evidence. Native video models are external comparison baselines, not mandatory runtime dependencies.
- Run the repository's current CI and tests, including Node/DSH tool registration, Linux and Windows regression suites and isolated lite environment. Check package contents with `npm pack --ignore-scripts --dry-run --json`. Reject bundled secrets, large weights, unintended files or unnecessary heavy dependencies; verify expected engine, DSH entrypoint and runtime assets.
- For changes affecting answers, routing, sampling, evidence, cost or performance, use a same-video/same-question baseline vs exact release candidate with fresh randomized clips and held-out real footage as appropriate. Keep answers hidden from the model; report strict and tentative accuracy separately, actual abstentions, paired counterfactual results, per-category coverage, evidence timestamp checks, end-to-end latency, observed usage, cost estimate and cost per correct answer. Do not infer accuracy from coverage or claim broad real-world superiority from a small or synthetic sample.
- Stop the public release if an important regression is unexplained, tests fail, spending exceeds authorization, exact candidate changes after paid testing, or a material compatibility claim is unverified. Fix and revalidate before release.

## 3. Prepare consistent public metadata

Before publishing, make one coherent version change and verify the exact release candidate:

- `package.json`: semantic version, accurate description, keywords, DSH bundle declaration, exports and required files.
- `README.md`: current version highlights, actual install and upgrade instructions, lite prerequisites, explicit Hybrid usage, supported/tested platforms and any compatibility limitations, privacy and API costs, accurate evidence-backed metrics and their scope, links to CI/benchmark/release. Keep useful historical results clearly labeled rather than silently rewriting them.
- `CHANGELOG.md`: version/date, accurate feature/fix/compatibility changes, migration notes, known limits.
- GitHub About/topics: update when functionality/positioning changes; retain `dsh-plugin` and relevant discovery topics. No inflated compression, privacy, benchmark, or cost guarantees.
- DSH community listing requirements: check current [submission requirements](https://dsh-plugin.org/zh/submit) and [official plugin index docs](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/plugin-market.zh.md), retain the existing public listing statement in README, MIT license and clear category (Tools & Capabilities / 工具与能力). Reuse the already-reviewed listing, not duplicate submission.
- Include up-to-date Web/Desktop install commands (`dsh plugin --profile web add dsh-video-understand` and Desktop's own CLI `dsh plugin --profile desktop add dsh-video-understand`), exact version spec where useful, and a practical invocation example. Recheck current host documentation; state precisely what has been tested rather than claiming generic desktop compatibility from CI.
- If market requirements evolve, revise this skill and its checklist in the same maintenance change; do not change distribution terms or add new permissions beyond maintainer authorization.

## 4. Publish and independently verify

1. Merge the approved candidate to main after release gate; ensure version, package manifest, changelog, docs and exact SHA agree.
2. Use existing `.github/workflows/publish.yml` (read it for current parameters) on main, with exact requested version. Validate and use npm OIDC trusted publishing; do not substitute plaintext tokens or bypass CI.
3. Wait for actual workflow conclusions. Verify the public npm package at `https://www.npmjs.com/package/dsh-video-understand` and registry (`npm view dsh-video-understand version`, `npm view dsh-video-understand@<VERSION> dist --json`, `npm view dsh-video-understand dist-tags --json`); inspect public tarball contents/size/integrity. Confirm latest equals intended version.
4. Create or update the GitHub Release `v<VERSION>` against the exact published commit, with concise Chinese and English notes, tested metrics with scope, install commands and known limitations, and link to npm. Verify the public release and tag resolve to the intended SHA. If the version/tag already exists, compare it instead of overwriting or re-publishing; never force-move a published tag. If npm accepted a publish but verification is delayed, check registry first rather than rerunning a publish.
5. Do not publish just because this skill is invoked for a docs update. Never claim a release succeeded from a workflow dispatch or an unverified tag alone.

## 5. Synchronize plugin markets

After the repos and npm release are consistent:

| Surface | Verify |
|---|---|
| [GitHub repository](https://github.com/ilps2/dsh-video-understand) | README, package manifest, About, topics, changelog |
| [GitHub Releases](https://github.com/ilps2/dsh-video-understand/releases) | correct latest/tag, notes and links |
| [npm](https://www.npmjs.com/package/dsh-video-understand) | package version, latest, package description, installability |
| [DSH Plugin Hub](https://dsh-plugin.org/plugins/ilps2/dsh-video-understand) | version, review status, page update time, accurate description, requirements and install command; actual index entry where accessible |
| [Awesome DSH Plugins](https://awesome-dsh-plugin.com/p/ilps2/dsh-video-understand/) | bilingual catalog headline, imported README, npm audit/version badge and actual `/plugins.json` entry independently |

These surfaces are not synchronized by the same mechanism:

- **Awesome DSH Plugins:** the headline is maintained separately in the existing [bilingual catalog YAML](https://github.com/awesome-dsh-plugin/awesome-dsh-plugin/blob/main/data/plugins/ilps2__dsh-video-understand.yml). Updating our README does not change that headline. If product positioning, dependencies or privacy behavior change, compare both YAML descriptions against the tagged release README. Prepare a one-file correction PR that edits only the existing `description.en` and `description.zh`, preserves `url`, `name` and `category`, and explains the factual changes; check for a pending duplicate first. Follow the [catalog author guide](https://awesome-dsh-plugin.com/guides/how-to-publish-dsh-plugin/) and [listing correction route](https://awesome-dsh-plugin.com/contact/). Do not edit generated READMEs/indexes or hardcode npm versions in the YAML; its npm audit version is probed separately using the package's repository backlink. Do not republish npm to refresh a catalog badge.
- **DSH Plugin Hub:** the existing Reviewed listing normally refreshes automatically from public repository metadata. Check the page version, page update time, requirements and copy separately from repository push date. If the page remains stale after the 24–48 hour follow-up window, prepare a data correction request for the [existing listing](https://dsh-plugin.org/plugins/ilps2/dsh-video-understand) via [Hub issues](https://github.com/dshplugin/dsh-plugin-hub/issues), per its [contact page](https://dsh-plugin.org/contact). Include current linked release and npm evidence; request removal of outdated blanket compression and dependency claims rather than resubmitting the plugin.
- **In-app vs web:** verify the machine-readable index used by the selected market when accessible, and installed version in the actual DSH host only when that host is available and testing is authorized. An unpinned npm install command may resolve the current npm latest even while web metadata is old; a current README or website badge alone proves neither an updated index nor an installed version. Record inaccessible surfaces as unverified, not synchronized.
- Describe Hybrid as an explicitly selected lightweight mode (`hybrid:true`) while the tool default is false; confirm the current implementation before asserting defaults or provider support. State Python/FFmpeg/FFprobe prerequisites, configured image model, remote visual consent, and optional heavy ASR/CLIP/YOLO accordingly. Use current release evidence, not a fixed version or historical accuracy guarantee.

Also discover any other existing relevant DSH indexes by exact repository/package name. Verify whether the index is maintained, official or community-run; never imply third-party approval is official. If the marketplace only crawls sources, there may be a delay. Do not claim the market is synchronized until its own page/index confirms it. Schedule a follow-up check in roughly 24–48 hours, with a stop after synchronization or a concrete blocker. If manual correction is required, prepare the exact submission/issue referencing public repo, release, npm and requested changes; obtain any additional authorization required before sending third-party communications. Don't create duplicate listings or submit private videos, credentials or answer keys.

## 6. Closeout receipt

Report a compact release receipt to the maintainer:

- Target version / exact released commit / gate outcome / relevant test links.
- GitHub README + About + release/tag verification and npm latest verification, with tarball size where measured.
- Each DSH listing: verified updated / awaiting crawler / manual action needed (with direct page link).
- Paid validation actual cost vs approved ceiling, if any; note no added cost when applicable.
- Pending items, next check and deadline. If blocked, preserve completed steps and state exactly what is missing.

For subsequent project changes, maintain this skill as the process evolves. Only mark a release fully synchronized when all required surfaces are independently verified or remaining third-party limitations are explicitly reported.
