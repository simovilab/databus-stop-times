# Media sources

The diagrams, infographics, slide deck and videos on the site are built from these files
by `simovi-media-kit` (a separate folder; its README has every YAML key). The output goes
to `docs/public/media/`. Never edit the output by hand.

| Folder | Holds |
|---|---|
| `media.yaml` | colours and shared facts (`vars:`) |
| `diagrams/`, `infographics/`, `decks/`, `videos/` | one YAML file per piece |

Run from the repository root, with `$KIT` set to the kit folder:

```bash
node $KIT/bin/media.mjs check docs/media                 # validate
node $KIT/bin/media.mjs preview docs/media <id> --at 12  # one picture
node $KIT/bin/media.mjs sheet docs/media <id>            # every scene or slide
node $KIT/bin/media.mjs build docs/media                 # build what changed
```

## Edit

- **A number:** change it in `vars:` in `media.yaml`, its only copy. Media pieces use
  `{{name}}`, pages `{{ name }}` and chart files `var:name`; all follow. The comment above
  a var names where the fact comes from.
- **A word:** edit the piece's YAML. In a video, `say:` is both narration and caption.
- **A scene:** add, move or delete an entry under `scenes:`. Keep one idea per scene and
  give it enough `seconds` to read.
- **A new video:** add `videos/<id>.yaml` with `id`, `title` and `scenes`, then add it to
  `docs/content/2.watch.md`.

Then `check`, look at the `sheet`, `build`, and run `pnpm generate && pnpm check` in `docs/`.

Accuracy results must name their study, date and number of held-out days. Do not show the
standalone publisher as a working product while serving is parked.
