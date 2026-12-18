
# AGENTS.md — Pelvic Motion Analyzer

## 1. Project Overview

Pelvic Motion Analyzer is a Python-based research application for analyzing running form using video-based human pose estimation.

The project focuses on:

- Running posture under N/A/P conditions
- Pelvic-region and trunk motion
- Joint kinematics
- Estimated body motion and vertical displacement
- Comparison of different pose estimation models
- Visualization and reproducibility of research results

N = Natural / Neutral reference
A = Anterior pelvic tilt instruction
P = Posterior pelvic tilt instruction

IMPORTANT:
N/A/P conditions describe experimental instructions.
They are not automatically verified anatomical pelvic positions.

The primary goal is scientifically defensible motion analysis, not merely visually convincing output.

---

## 2. Development Environment

Primary agent harness:
Pi Coding Agent

Primary model provider:
OpenAI Codex

Primary development OS:
Windows 11

Primary language:
Python

Existing application:
Pelvic Motion Analyzer

Preserve existing project conventions, file organization, dependency management, and technology choices.

Inspect actual project files before assuming the framework, entry point, or dependency versions.

Do not assume Claude Code or the Codex CLI is installed.

Use Pi's native tools for:
- Reading files
- Editing files
- Writing files
- Running shell commands
- Running tests

Do not use unavailable tools or invent execution results.

---

## 3. GStack Integration

GStack skills are available through the configured skill directories.

### Skill Discovery

Before applying a skill:

1. Inspect the available skill catalog.
2. Confirm that the relevant skill is installed.
3. Read its actual SKILL.md.
4. Load only the references needed for the task.
5. Check compatibility with Pi Coding Agent.

Never assume a hardcoded Claude Code skill path.

Resolve paths from the installed environment.

### Skill Selection

Use GStack only when it provides clear value.

Suggested mapping:

- office-hours:
  Ambiguous requirements or significant research-design questions.

- autoplan:
  Large, multi-component features requiring architecture and implementation planning.

- plan-eng-review:
  Complex architecture or dependency changes, if installed.

- review:
  Substantial implementation changes or potentially risky modifications.

- qa:
  Testable application interfaces when compatible QA tools exist.

Do not run all skills automatically.

Do not combine autoplan with redundant planning reviews unless a specific unresolved issue requires them.

For simple modifications, implement directly.

### Pi Compatibility

Some GStack skills may reference Claude Code-specific tools.

Before executing a skill:

- Check required tools.
- Verify that equivalent Pi tools are available.
- Preserve the skill's intent where practical.
- Do not blindly execute incompatible commands.
- Do not claim the skill completed if required steps failed.

Use subagents only when a compatible Pi extension is installed.

Do not assume safety hooks or automatic review gates are active without verification.

---

## 4. Development Workflow

### Small Changes

Examples:
- UI label changes
- Small bug fixes
- Minor visualization adjustments

Workflow:

1. Inspect relevant code.
2. Make the minimal change.
3. Run focused tests.
4. Report results.

Avoid unnecessary planning and full-project reviews.

### Substantial Features

Examples:
- Adding RTMPose
- Integrating MotionBERT
- Refactoring pose estimation
- Changing COM calculations
- Modifying experimental analysis
- Changing session data structures

Workflow:

1. Understand current implementation.
2. Identify affected components.
3. Create an implementation plan.
4. Review architectural risks.
5. Implement incrementally.
6. Run automated tests.
7. Perform code review.
8. Perform UI QA where possible.
9. Report results and limitations.

Prefer incremental implementation over large rewrites.

---

## 5. Existing Functionality Must Be Preserved

Do not remove or break existing features.

Preserve, when present:

- MediaPipe pose estimation
- Video upload and processing
- Baseline posture registration
- N/A/P condition management
- Running-form analysis
- Trunk and joint-angle calculations
- Estimated COM / hip midpoint analysis
- Vertical displacement analysis
- Heart-rate functionality
- CSV export and import
- Session management
- Visualization and video rendering

An existing feature must not be silently disabled because a new feature is incompatible.

Use regression tests after changing shared components.

Preserve unrelated user changes.

---

## 6. Pose Estimation Architecture

The application may use multiple pose estimation engines.

Supported or planned engines:

- MediaPipe Pose
- RTMPose
- MotionBERT through MMPose

### MediaPipe

Preserve the existing 33-landmark implementation.

Do not change its landmark definitions or analysis results without an explicit reason.

### RTMPose

Use rtmlib where compatible with the environment.

HALPE26 is the preferred initial candidate.

Confirm the actual model configuration and API before implementation.

Do not assume that RTMPose and MediaPipe use identical landmark indices.

### Common Pose Interface

Prefer a shared abstraction for pose estimation.

Example:

PoseEstimator
  - estimate_image()
  - estimate_frame()
  - estimate_video()
  - get_model_info()

Use a common result format containing:

- frame_id
- timestamp_ms
- model_name
- model_version
- landmark_schema
- keypoints
- confidence
- coordinate_system
- valid

Preserve model-specific raw results.

### Landmark Mapping

Create explicit mapping tables.

Use anatomical joint names rather than hardcoded model-specific indices in shared analysis code.

Missing or incompatible joints must be represented as unavailable.

Never fabricate missing landmarks.

### Model Comparison

Compare models using identical video frames and timestamps.

Use only anatomically compatible landmarks.

Model disagreement alone does not establish which model is more accurate.

Accuracy claims require independent reference measurements.

---

## 7. MotionBERT and 3D Visualization

MotionBERT is an optional 3D pose estimation component.

Its purpose is to generate an AI-estimated 3D skeleton from an existing running video.

Primary input:
Existing MP4 videos recorded using a smartphone.

Do not require an iPhone or OpenCap workflow.

### Environment Isolation

MMPose, MMCV, PyTorch, and related packages may have strict version dependencies.

Do not overwrite the working 2D analysis environment merely to install 3D dependencies.

Prefer a separate Python environment or isolated execution process when needed.

The 3D component must fail independently.

MediaPipe and RTMPose should remain usable even when MotionBERT is unavailable.

### 2D-to-3D Compatibility

Do not assume HALPE26 keypoints can be passed directly to MotionBERT.

Verify:

- Joint count
- Joint ordering
- Skeleton definitions
- Input coordinate system
- Normalization
- Temporal input requirements

Prefer a supported MMPose 3D inference pipeline before creating a custom adapter.

### Scientific Limitations

Monocular 3D pose estimation produces inferred coordinates.

Do not present these results as equivalent to calibrated multi-camera motion capture.

Do not claim absolute 3D positioning or metric accuracy without validation.

Use the label:

"AI-estimated 3D Pose"

3D visualization is supplementary unless its measurement accuracy has been independently validated.

---

## 8. Scientific Integrity

This is a research application.

Scientific validity takes priority over making outputs appear complete.

### Anatomical Pelvic Tilt

MediaPipe HIP landmarks are not anatomical ASIS/PSIS landmarks.

Do not calculate anatomical anterior/posterior pelvic tilt directly from HIP landmarks alone.

Differentiate:

- Anatomical pelvic tilt
- Trunk inclination
- Hip midpoint displacement
- Pelvic-region motion proxies

If a measurement cannot be supported, return N/A or an appropriate uncertainty status.

### Estimated Center of Mass

Hip midpoint is not the whole-body center of mass.

Never label hip midpoint coordinates as full-body COM without an appropriate estimation model.

For estimated COM, document:

- Estimation method
- Input landmarks
- Assumptions
- Coordinate system
- Units
- Known limitations

Do not invent real-world units from normalized image coordinates.

### Running Economy

Video-based vertical displacement is not a direct measurement of running economy.

Do not infer oxygen consumption or metabolic energy expenditure without a validated measurement or estimation method.

Do not describe gravitational potential-energy variation as measured metabolic energy loss.

### N/A/P Classification

Distinguish:

- Intended posture condition
- Observed kinematic differences
- Anatomically verified pelvic tilt

A classification based only on trunk angle or hip displacement must not be presented as verified anatomical pelvic tilt.

### Research Results

Never fabricate:

- Measurement results
- Accuracy scores
- Statistical significance
- Model performance
- Experimental validation
- Literature references

Clearly distinguish demonstration data, mock data, and real experimental data.

---

## 9. Video Processing and Measurements

Preserve video timing and coordinate definitions.

For each frame, maintain:

- Frame identifier
- Timestamp
- Original video reference
- Pose model
- Landmark coordinates
- Confidence values
- Derived metrics

Account for:

- Camera orientation
- Image resolution
- Mirroring
- Frame rate
- Missing frames
- Detection failures
- Coordinate-system differences

When using filters or smoothing:

- Document the method.
- Record parameters.
- Preserve raw measurements.
- Avoid silently altering existing research results.

Rendered videos must use the same numerical data as the exported analysis.

Changing overlay display settings should not trigger unnecessary model inference.

---

## 10. Research Data and Reproducibility

Preserve original recordings and raw analysis outputs.

Do not overwrite original video files.

Organize results by:

- Participant
- Session
- Experimental condition
- Pose estimation model

Record sufficient metadata to reproduce an analysis:

- Model name and version
- Relevant package versions
- Video identifier
- Analysis parameters
- Timestamp settings
- Normalization method
- Filtering configuration
- COM estimation method
- Experimental condition

Preserve existing CSV compatibility.

Use explicit schema versions when changing stored data structures.

Keep mock data separate from actual research data.

Do not commit private participant recordings or personally identifying research data without authorization.

---

## 11. Testing Requirements

Use automated tests appropriate to the changed components.

### Pose Estimation

Verify:

- Landmark mapping
- Left/right consistency
- Coordinate conversion
- Missing landmark handling
- Confidence thresholds
- Frame alignment

### Biomechanical Calculations

Verify:

- Angle calculations
- Sign conventions
- Normalized displacement
- Height-axis direction
- COM-related calculations
- Missing-data behavior

Use synthetic coordinates for mathematical unit tests.

Synthetic tests must not be reported as evidence of real-world measurement accuracy.

### Video Processing

Verify:

- Input decoding
- Frame timestamp preservation
- Skeleton rendering
- Numerical overlays
- Browser-compatible MP4 output
- Exported video duration

### Regression Testing

Verify existing functionality after shared-code changes.

Do not report tests as passed unless actually executed.

Distinguish:

- Passed
- Failed
- Not run
- Blocked by environment
- Requires real-video validation

---

## 12. Performance and Token Efficiency

Prefer focused repository searches.

Avoid repeatedly reading unchanged files.

Reuse existing implementations where practical.

Do not create duplicate analysis pipelines without justification.

Cache expensive inference results when safe.

Avoid re-running model inference when only visualization settings change.

For large videos:

- Process frames incrementally.
- Avoid loading every frame into memory.
- Support shorter analysis intervals.
- Preserve partial results safely where appropriate.

Do not invoke multiple equivalent reviews without a clear benefit.

---

## 13. Quality Assurance

Use the smallest useful verification scope first.

For UI changes:

- Check that the application starts.
- Verify that the relevant page renders.
- Test the affected workflow.
- Verify that numerical results match exported data.

Use GStack QA only when the required browser or testing tools are available and compatible with Pi.

If browser automation is unavailable, perform the supported checks and report the remaining manual verification.

Never claim visual QA was completed without actual evidence.

---

## 14. Safety and Approval

Never expose:

- Credentials
- Tokens
- Authentication files
- Private research data

Require explicit user approval before:

- Destructive file operations
- Overwriting existing research datasets
- Git pushes
- Pull request creation
- Production deployments
- Sending project content to external AI review services

Do not silently discard unrelated modifications.

Do not alter scientifically significant calculation formulas without explaining the consequences.

Stop and report unsupported operations instead of pretending they succeeded.

---

## 15. Completion Report

After a substantial task, report:

1. Files changed
2. Features implemented
3. Model and dependency changes
4. Tests actually executed
5. Test results
6. UI verification results
7. Scientific or measurement limitations
8. Remaining risks
9. Unresolved issues

Keep the report factual and concise.

Do not claim implementation or validation that has not been performed.

---

## 16. Development Priorities

For Pelvic Motion Analyzer, prioritize:

1. Correctness of scientific measurements
2. Preservation of existing research data
3. Stability of MediaPipe analysis
4. RTMPose compatibility
5. Reproducible model comparisons
6. Reliable visualization and exports
7. Optional MotionBERT 3D visualization
8. Performance optimization

When priorities conflict, preserve measurement validity and existing functionality over new features.

The project must remain usable even if optional 3D functionality fails.
