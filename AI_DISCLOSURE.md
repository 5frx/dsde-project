# AI Disclosure

This document describes how AI tools were used in the development of this project.

## Tools Used

- **Claude** — code generation
- **Gemini** — limited assistance on the vehicle-counting code
- **Nemotron** — code review and cleanup

## Scope of Use

| Component | AI involvement |
|-----------|----------------|
| `VIZ/` (Streamlit dashboard) | Written with **Claude** |
| `DS/` (statistical analysis) | Written with **Claude** |
| Vehicle counting in `DE/base_and_object_detection/` | **Hand-coded**, with **limited assistance from Gemini** |
| Everything else (`DE/` orchestration and API clients, project setup, documentation) | **Hand-coded**, with **Nemotron** reviewing the work and cleaning up any errors it found |

## Details

- The **VIZ** and **DS** layers were built with Claude's assistance.
- The vehicle-counting portion of `DE/` (`DE/base_and_object_detection/`) was hand-coded with only limited help from Gemini.
- The remaining components — including data engineering (`DE/`) orchestration, the external API clients, and project configuration — were written by hand. Nemotron was used as a second set of eyes: it checked the handwritten code throughout and corrected or cleaned up anything that was wrong.

No other AI tools were used in the development of this project.
