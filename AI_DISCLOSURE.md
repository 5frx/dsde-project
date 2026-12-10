# AI Disclosure

This document describes how AI tools were used in the development of this project.

## Tools Used

- **Claude** — code generation
- **Nemotron** — code review and cleanup

## Scope of Use

| Component | AI involvement |
|-----------|----------------|
| `VIZ/` (Streamlit dashboard) | Written with **Claude** |
| `DS/` (statistical analysis) | Written with **Claude** |
| Everything else (`DE/`, API clients, object detection, project setup, documentation) | **Hand-coded**, with **Nemotron** reviewing the work and cleaning up any errors it found |

## Details

- The **VIZ** and **DS** layers were built with Claude's assistance.
- The remaining components — including data engineering (`DE/`), the external API clients, the YOLOv8 vehicle detection code, and project configuration — were written by hand. Nemotron was used as a second set of eyes: it checked the handwritten code throughout and corrected or cleaned up anything that was wrong.

No other AI tools were used in the development of this project.
