---
description: Grow a few hand-labeled images into a labeled dataset, with few pictures
argument-hint: [project name or id]
---
Follow the "few hand-labeled images" workflow of the yaap-annotation skill on the YAAP project "$ARGUMENTS"
(if empty, call list_projects and ask which one): score SAM 3 prompts against my labels, find-all with the
winners, sample-check, then start_bootstrap. Tell me which classes SAM 3 can't find and how many pictures
you looked at.
