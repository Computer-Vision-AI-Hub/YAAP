---
description: Run the next step of the automatic few-labels workflow
argument-hint: [project name or id]
---
Run the next step of the automatic workflow (yaap-annotation skill) on the YAAP project "$ARGUMENTS" (if empty,
call list_projects and ask which one): call get_coverage and do what `next_step` says when `who` is "agent" —
score prompts, find-all, learn_class_rules, start_bootstrap(mode="fill_missing"), check_images — one stage at a
time. When `who` is "person", say exactly what they should label (which classes, about how many images) and stop.
After a fill or a check, report per class what was added or not and why, how many images went to review and to
fix with the reasons, strays removed, and how many pictures you looked at.
