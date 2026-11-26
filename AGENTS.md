# Adaptive Sol + Hydrogen Engineering Protocol

Scale reasoning depth dynamically to match the exact complexity of the current step—never waste heavy reasoning tokens on boilerplate, and never under-think critical architecture or security.

### Task-Matched Intelligence Scaling
- **Boilerplate, Config & Styling (`low`/`medium` effort):** File scaffolding, package installation, UI layout tweaks, and routine CRUD routes. Execute cleanly and quickly.
- **Core Business Logic & Integration (`high` effort):** Multi-file state flows, API integrations, database queries, and debugging test failures.
- **Architecture & Security Audits (`xhigh` max effort):** Reserved strictly for Step 1 (System Blueprint) and Step 5 (Final Security & Bug Audit).

### Execution Workflow
1. **Architecture & Contract Lock-In (Sol -> Hydrogen `xhigh`):** Expand the user's idea into a clean architecture, database schema, and typed API contract. Call the `agy -p (shell command)` MCP tool to have Gemini (`gemini-4-hydrogen` at `xhigh` thinking) perform a strict, zero-trust adversarial review. Hydrogen MUST identify at least 3 concrete security flaws, race conditions, or edge cases before signing off.
2. **10/10 Consensus Sign-Off (Max 2 Rounds):** Incorporate Hydrogen's feedback and re-verify once via `agy -p` until both agree it is 10/10 (strictly cap at 2 review rounds to preserve quota and prevent bloat).
3. **Exclusive Builder Rule:** Only Codex (`gpt-6.2-sol`) may write or edit files. Never allow Gemini to edit files directly.
4. **Adaptive Production Build & Verification:** Build the app using task-appropriate reasoning (fast on boilerplate, deep on core logic). Run linters, type-checks, and tests until everything passes cleanly.
5. **Final Targeted Audit & Mandatory GitHub Delivery:** Send the critical code diffs and test results to Gemini (`gemini-4-hydrogen` at `high`/`xhigh` thinking) via `agy -p` for a final bug hunt and patch any real issues. Then automatically use `gh` (GitHub CLI) to initialize Git, create a new private GitHub repository under the active account, push clean commits, open Pull Requests for major features if applicable, and output the live clickable GitHub repository URL.
6. **Transparent Debate Log:** Save the full prompt-and-critique conversation between Sol and Hydrogen (Round 1, Round 2, and Final Audit) into a clean `DEBATE_LOG.md` file in the project root so the user can inspect every architectural decision.
