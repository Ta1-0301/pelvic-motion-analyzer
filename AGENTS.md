## GStack Integration

### Environment

- The primary agent harness is Pi Coding Agent.
- OpenAI Codex is the primary model provider.
- GStack skills are loaded from the configured skill directories.
- Preserve existing project conventions and technology choices.

### Skill Selection

- Discover relevant skills from the available skill catalog.
- Load the corresponding SKILL.md before applying a skill.
- Use only skills that are relevant to the current task.
- Do not load all skill instructions simultaneously.
- Prefer direct implementation for simple changes.

### Development Workflow

For substantial features:

1. Understand requirements using office-hours when necessary.
2. Create a development plan using autoplan or plan-eng-review.
3. Implement changes incrementally.
4. Run appropriate automated tests.
5. Review changes using review.
6. Perform QA when the project has a testable interface.
7. Report results, remaining risks, and unresolved issues.

### Pi Compatibility

- Use Pi's native tools for reading, editing, writing, and shell execution.
- Resolve skill references using their actual installed paths.
- Do not assume Claude Code or Codex CLI tools are available.
- If a required tool is unavailable, report the limitation.
- Do not fabricate subagent results, test results, or review evidence.
- Use subagents only when a compatible extension is installed.
- Do not claim safety hooks are enforced unless they are verified.

### Token Efficiency

- Avoid unnecessary planning and repetitive reviews.
- Load supplementary references only when needed.
- Avoid repeated reading of unchanged files.
- Prefer focused repository searches over full repository scans.
- Do not run multiple equivalent reviews without a clear purpose.

### Quality and Safety

- Preserve unrelated user changes.
- Verify implementation with actual test results.
- Never expose credentials or authentication files.
- Require explicit approval before destructive operations, external AI reviews, Git pushes, PR creation, or production deployments.
- Report unsupported steps instead of silently skipping them.
