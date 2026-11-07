# How we work

1. **One folder, one owner.** Edit only your own files (see CODEOWNERS). To change someone else's, open an Issue or ask.
2. **No direct pushes to `main`.** Work on a branch, open a Pull Request, get 1 approval, merge, delete the branch.
3. **Branch names:** `part3/cp-core`, `part4/coverage-plots`, `report/intro`.
4. **Commit messages:** `part3: add finite-sample quantile`. Small, frequent commits.
5. **Never change** the split (`split_membership.csv`) or random seeds. Test labels are not used to tune anything.
6. **Notebooks:** only the owner edits a notebook. Clear outputs (or keep them small) before committing so diffs are readable. It must run top to bottom.
7. **Report:** Markdown, one file per section in `report/`. Figures go in `report/figures/` as `fig_<part>_<name>.png`. Every number in text comes from a file in the repo.
8. **Tasks:** one GitHub Issue per deliverable, with owner and due date; move it on the Project board (Todo / In progress / Review / Done).
9. **Tags:** `v0.1-part1-2`, `v0.2-cp-core`, `v1.0-submission`.
