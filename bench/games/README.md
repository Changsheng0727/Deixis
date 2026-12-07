# DeixisBench games track

Four solved turn-based games rendered as web pages and turned into pointing
items. The track shows pointing on screens beyond apps and later drives a demo
where people play against the model. All names, art and rules text are our
own (CSS and inline SVG, flat design); no trademarked game name, logo or look
is used.

## Games

- **fourrow** (working name, shown as "Fourfall"): four in a row on a 7 x 6
  grid with gravity drop. Rules line: "Drop a disc into a column. Four of
  your color in a line wins." Elements: 7 column drop buttons
  (`fourrow_col_1..7`, role button), 42 cells (`fourrow_cell_<col>_<row>`,
  role cell, row 1 at the bottom), a win-line highlight on finished boards
  (`fourrow_winline`, role line), drawn only when the URL carries
  `?highlight=1` (for the demo; benchmark renders leave it off).
- **sticks** ("Stickrows"): Nim with four rows of 1, 3, 5, 7 sticks; a move
  takes one or more sticks from one row, taking the last stick wins. Rules
  line: "Click a stick to take it and every stick to its right. Whoever takes
  the last stick wins." Elements: 4 rows (`sticks_row_1..4`, role row) and
  each stick (`sticks_stick_<row>_<i>`, role stick).
- **three** ("Threefold"): three in a row on 3 x 3. Rules line: "Place your
  mark on the grid. Three in a row wins." Elements: 9 cells
  (`three_cell_<row>_<col>`, role cell, row 1 at the top) and the win-line
  highlight (`three_winline`, role line), drawn only with `?highlight=1`.
- **mines** ("Minefield"): a mine-field logic puzzle on 9 x 9 with 10 mines
  or 16 x 16 with 40 mines. Rules line: "Reveal cells without hitting a mine.
  A number counts the mines next to it." Elements: every cell
  (`mines_cell_<row>_<col>`, role cell, row 1 at the top), every row
  (`mines_row_<row>`, role row), the restart button (`mines_restart`, role
  button), the mine counter (`mines_counter`, role status), the timer
  (`mines_timer`, role status), the status pill (`mines_status`, role
  status) and the move counter (`mines_moves`, role status). Covered cells
  are raised tiles, revealed cells flat, flags and the mine icon are original
  inline SVG, and the number palette keeps 4.5:1 contrast in both themes.

Every page also shows the title, the rules line, a turn or status pill and a
move counter; the four pages share one family stylesheet (`games.css`) with a
distinct accent per game (fourrow blue, sticks teal, three violet, mines
amber). Pages read the position as JSON in the URL hash and render in the six
locales (en, tr, de, ja, ko, zh; strings in `locales/<lang>.json`, same font
handling as bench/apps), light and dark themes, mobile 390 x 844 (dpr 2),
desktop 1280 x 800 and fullhd 1920 x 1080.

## Solvers

`solvers.py`: fourrow exact negamax with alpha-beta over bitboards and a
transposition table (only positions with at least 16 discs; sparser positions
can explode and are rejected), sticks the nim-sum rule, three full minimax.
Each returns the game value (1 win, 0 draw, -1 loss for the side to move) and
the set of optimal moves.

For mines, `solve_mines` enumerates every mine assignment of the frontier
(covered, unflagged cells next to a revealed number) in components of at most
24 cells that satisfies all revealed numbers and fits the remaining mine
count, with off-frontier cells and oversized components absorbing the
leftover mines. It returns the covered cells that are certainly safe and the
cells that are certainly mines; flags count as known mines. Tests compare it
against brute force on boards with at most 16 covered cells and against the
hand-checked 1-1 and 1-2-1 edges.

## Items

`make_items.py` samples legal positions by seeded random play, renders
screens with Playwright like bench/render.py and writes the out-v2 schema
(id, image, image_size, instruction, task, target, drag_start, drag_end,
absent, lang, app, viewport, theme). Instructions come from per-locale
templates in `instructions.py`. The non-English templates (and the non-English
page strings in `locales/`) are machine-written; English is hand-written.

- point (task click): explicit targets, for example "drop a disc in column 5",
  "the empty middle cell", "the third stick in the second row", "the cell at
  row 4, column 7", "the cell showing 3" (only when unique), "the restart
  button", "the mine counter". Target = the element box.
- box (task box): "the winning line" on finished fourrow or three boards
  (row and column wins only; the bounding box of a diagonal win says nothing
  about the line), "the whole second row of sticks", "the 3 x 3 block around
  the cell showing 4" (only when that cell is unique and the block fits),
  "row 5 of the board". Target = the union of the winning cells' element
  boxes, the row element box, or the union of the 3 x 3 block's cells.
- absent (task not_found): asks for something not on the board, for example
  "the fourth stick in the first row" when that row has one stick, "the disc
  in column 7 row 1" when that cell is empty, "the cell showing 7" when no
  cell shows 7, "the flag in row 2" when row 2 has no flag.
- play (items-play.jsonl, task click): "make the best move". `targets` lists
  the boxes of every optimal move from the solver; `target` is the first of
  them. On sticks an optimal move (row, take) on a row of n sticks targets
  the stick at 1-based index n - take + 1, the stick whose click takes
  exactly that many. On mines there are two play families: "reveal a cell
  that is certainly safe" (targets = every certainly safe covered cell) and
  "flag a cell that is certainly a mine" (targets = every certain mine),
  each only on positions where that set is nonempty. Play positions always
  have a best move that is not every legal move.

Item counts per game and kind, split by language (point/box/absent/play):

| game    | kind   | total | en | tr | de | ja | ko | zh |
|---------|--------|-------|----|----|----|----|----|----|
| fourrow | point  | 300   | 51 | 51 | 49 | 49 | 50 | 50 |
| fourrow | box    | 150   | 24 | 24 | 25 | 28 | 25 | 24 |
| fourrow | absent | 150   | 25 | 24 | 25 | 26 | 26 | 24 |
| fourrow | play   | 300   | 50 | 50 | 50 | 50 | 51 | 49 |
| sticks  | point  | 300   | 49 | 50 | 49 | 50 | 51 | 51 |
| sticks  | box    | 150   | 24 | 26 | 24 | 25 | 26 | 25 |
| sticks  | absent | 150   | 25 | 24 | 24 | 26 | 26 | 25 |
| sticks  | play   | 300   | 49 | 52 | 49 | 51 | 49 | 50 |
| three   | point  | 300   | 48 | 52 | 49 | 49 | 51 | 51 |
| three   | box    | 150   | 26 | 24 | 25 | 24 | 26 | 25 |
| three   | absent | 150   | 25 | 25 | 25 | 25 | 25 | 25 |
| three   | play   | 300   | 48 | 52 | 50 | 50 | 50 | 50 |
| mines   | point  | 300   | 51 | 50 | 51 | 48 | 51 | 49 |
| mines   | box    | 150   | 24 | 24 | 25 | 24 | 28 | 25 |
| mines   | absent | 150   | 26 | 24 | 27 | 24 | 25 | 24 |
| mines   | play   | 300   | 48 | 51 | 51 | 50 | 51 | 49 |

3600 items over 447 screens. Image packs per game: fourrow 20.0 MB, sticks
5.6 MB, three 6.0 MB, mines 5.1 MB (36.8 MB total, gitignored). A 5-item
sample is committed in `sample-items.jsonl`.

## Regenerate

From the repository root (CPU only, in a venv with `bench/requirements.txt`):

```bash
python3 bench/games/make_items.py
python3 bench/games/validate.py
python3 -m pytest -q bench/games
python3 bench/games/make_sheets.py
```

`make_items.py` writes `out/` (gitignored): `screens/*.png`, `screens.jsonl`
(position and element boxes per screen), `items.jsonl` (point, box, absent)
and `items-play.jsonl` (play). `--games`, `--locales`, `--themes`,
`--viewports` and `--out` select subsets. `make_sheets.py` composes one
contact sheet per game under `out/sheets/` (en and ja, light and dark,
mobile and desktop) for visual review.

## Scoring

`score_play.py` re-scores a harness out.jsonl for the play file: a point
inside any of `targets` is correct, a refusal is wrong. It prints accuracy
overall and per game and language:

```bash
python3 bench/games/score_play.py --pred <harness out.jsonl>
```

`validate.py` checks that ids are unique, every target box lies inside the
image and matches a DOM element (or the winning-line or 3 x 3 block union for
box items), absent items have no target, and play targets equal one of the
solver's sets.
