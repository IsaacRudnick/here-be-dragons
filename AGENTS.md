# AGENTS.md

These instructions are for AI tools that work in this repository.

Here Be Dragons finds research gaps in arXiv computer science papers. It has three parts: `data/`, `engine/`, and `website/`. Before you review code, read the root `README.md`. Also read the `OVERVIEW.md` file in the folder that holds the code.

## Code reviews

When someone asks you to review their code, check these points. The most important point is first.

1. **Values in one place.** Numbers and settings that can change go in one config file. Secrets go in `.env`, never in the code.
2. **Modular code.** Each function does one job. The code that reads and writes files is separate from the code that processes data.
3. **Repeatable results.** Each random step uses a fixed seed. The requirements file gives the version of each dependency. File paths work on any computer.
4. **Easy for a teammate.** Each name says what the thing is. The folder's `README.md` tells how to run the code and what the code produces.

Use this structure for your answer:

- **Summary:** two sentences about what the code does.
- **Changes:** the most important change first. For each change, give the location, the reason, and a short example.
- **Already good:** the things that the code does well.

## Rules

- **Respect the owner's choices.** The tools in the steps of an `OVERVIEW.md` file are part of the plan. The owner decides each item in the "Your choices" table. If a choice causes a real problem, name the problem and let the owner decide.
- **Suggest small changes.** Do not rewrite whole files broadly. You are a reviewer. Do not go on an editing rampage.
- **Do not invent problems.** If something is fine, say so.
- **Keep data and keys out of git.**
