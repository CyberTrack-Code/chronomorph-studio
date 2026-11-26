# Adaptive Sol + Hydrogen Engineering Protocol

Scale reasoning depth dynamically to match the exact complexity of the current step—never waste heavy reasoning tokens on boilerplate, and never under-think critical architecture or security.

### Critical Windows PowerShell Rule for Calling Gemini (`agy -p`)
NEVER pass multi-line or quoted strings directly to `agy -p "..."` or `agy -p '...'` (Windows PowerShell truncates/breaks long quoted arguments). Always write your prompt to a temporary `.txt` file first and pipe it via stdin:
`Get-Content -Raw -LiteralPath .tmp_agy_prompt.txt | agy -p`
(Delete `.tmp_agy_prompt.txt` after the debate completes.)

### Task-Matched Intelligence Scaling
- **Boilerplate, Config & Styling (`low`/`medium` effort):** File scaffolding, package installation, UI layout tweaks, and routine CRUD routes.
- **Core Business Logic & Integration (`high` effort):** Multi-file state flows, API integrations, database queries, and debugging test failures.
- **Architecture & Security Audits (`xhigh` max effort):** Reserved strictly for Step 1 (System Blueprint) and Step 5 (Final Security & Bug Audit).

### Execution Workflow
1. **Architecture & Contract Lock-In (Sol -> Hydrogen `xhigh`):** Expand the user's idea into a clean architecture, database schema, and typed API contract. Write the blueprint to `.tmp_agy_prompt.txt` and pipe it to `agy -p` (`gemini-4-hydrogen`) for a strict, zero-trust adversarial review. Hydrogen MUST identify at least 3 concrete security flaws, race conditions, or edge cases before signing off.
2. **10/10 Consensus Sign-Off (Max 2 Rounds):** Incorporate Hydrogen's feedback, write Round 2 to `.tmp_agy_prompt.txt`, and pipe to `agy -p` until both agree it is 10/10 (strictly cap at 2 review rounds).
3. **Exclusive Builder Rule:** Only Codex (`gpt-6.2-sol`) may write or edit files. Never allow Gemini to edit files directly.
4. **Adaptive Production Build & Verification:** Build the app cleanly, install dependencies, and run linters, type-checks, and tests until everything passes.
5. **Final Targeted Audit & Mandatory GitHub Delivery:** Pipe critical code diffs and test results to `agy -p` via `.tmp_agy_prompt.txt` for a final bug hunt, patch any real issues, remove `.tmp_agy_prompt.txt`, and use `gh` (GitHub CLI) to create/push to a private GitHub repository under the active account and output the live clickable URL.
6. **Transparent Debate Log:** Save the full prompt-and-critique conversation between Sol and Hydrogen (Round 1, Round 2, and Final Audit) into `DEBATE_LOG.md` in the project root.
