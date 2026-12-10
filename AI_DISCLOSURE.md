# AI Disclosure

This document describes how AI tools were used in the development of this project.

## Tools Used

- **Claude** — code generation
- **Gemini** — limited assistance on the vehicle-counting code
- **Nemotron** — review and cleanup across the entire project

## Scope of Use

| Component | AI involvement |
|-----------|----------------|
| `VIZ/` (Streamlit dashboard) | Written with **Claude** |
| `DS/` (statistical analysis) | Written with **Claude** |
| Vehicle counting in `DE/base_and_object_detection/` | **Hand-coded**, with **limited assistance from Gemini** |
| Everything else (`DE/` orchestration and API clients, project setup, documentation) | **Hand-coded with Claude's assistance**, plus **Nemotron** review and cleanup |
| Whole project | Reviewed by **Nemotron**, which cleaned up anything it found wrong |

## Details

- The **VIZ** and **DS** layers were built with Claude's assistance.
- The vehicle-counting portion of `DE/` (`DE/base_and_object_detection/`) was hand-coded with only limited help from Gemini.
- The remaining components — including data engineering (`DE/`) orchestration, the external API clients, and project configuration — were written by hand with Claude's assistance.
- **Nemotron was used as a second set of eyes over the whole project**, regardless of which tool or person wrote each part. It checked everything and corrected or cleaned up anything that was wrong.

No other AI tools were used in the development of this project.
