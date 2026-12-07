"""Instruction templates for the DeixisBench games track, per locale.

The English templates are hand-written; tr, de, ja, ko and zh are
machine-written translations (see bench/games/README.md). Placeholders:
{col} {row} {stick} digits, {ord_row} {ord_stick} ordinal words,
{color} disc color, {mark} X or O, {cell} named three cell, {n} a number
shown on a mines cell.
"""

from __future__ import annotations

import random

LOCALES = ("en", "tr", "de", "ja", "ko", "zh")

# Ordinal words, index 0 = first. ja/ko/zh carry their counter words.
# Rows go to 16 for the 16 x 16 mines board.
ORD_ROWS = {
    "en": ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth"],
    "tr": ["birinci", "ikinci", "üçüncü", "dördüncü", "beşinci", "altıncı", "yedinci", "sekizinci", "dokuzuncu", "onuncu", "on birinci", "on ikinci", "on üçüncü", "on dördüncü", "on beşinci", "on altıncı"],
    "de": ["erste", "zweite", "dritte", "vierte", "fünfte", "sechste", "siebte", "achte", "neunte", "zehnte", "elfte", "zwölfte", "dreizehnte", "vierzehnte", "fünfzehnte", "sechzehnte"],
    "ja": [f"{n}行目" for n in range(1, 17)],
    "ko": ["첫 번째 줄", "두 번째 줄", "세 번째 줄", "네 번째 줄", "다섯 번째 줄", "여섯 번째 줄", "일곱 번째 줄", "여덟 번째 줄", "아홉 번째 줄", "열 번째 줄", "열한 번째 줄", "열두 번째 줄", "열세 번째 줄", "열네 번째 줄", "열다섯 번째 줄", "열여섯 번째 줄"],
    "zh": ["第一行", "第二行", "第三行", "第四行", "第五行", "第六行", "第七行", "第八行", "第九行", "第十行", "第十一行", "第十二行", "第十三行", "第十四行", "第十五行", "第十六行"],
}
ORD_STICKS = {
    "en": ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"],
    "tr": ["birinci", "ikinci", "üçüncü", "dördüncü", "beşinci", "altıncı", "yedinci"],
    # Accusative masculine, for "den ... Stab".
    "de": ["ersten", "zweiten", "dritten", "vierten", "fünften", "sechsten", "siebten"],
    "ja": [f"{n}本目" for n in range(1, 8)],
    "ko": ["첫 번째", "두 번째", "세 번째", "네 번째", "다섯 번째", "여섯 번째", "일곱 번째"],
    "zh": ["第一根", "第二根", "第三根", "第四根", "第五根", "第六根", "第七根"],
}

# fourrow disc colors per player.
COLORS = {
    "en": {1: "red", 2: "yellow"},
    "tr": {1: "kırmızı", 2: "sarı"},
    "de": {1: "rote", 2: "gelbe"},
    "ja": {1: "赤", 2: "黄"},
    "ko": {1: "빨간", 2: "노란"},
    "zh": {1: "红色", 2: "黄色"},
}

MARKS = {1: "X", 2: "O"}

# Named three cells, row-major from the top left (cell 1 = top-left, 5 = centre).
CELLS = {
    "en": ["top-left", "top-middle", "top-right", "middle-left", "middle", "middle-right", "bottom-left", "bottom-middle", "bottom-right"],
    "tr": ["sol üstteki", "üst ortadaki", "sağ üstteki", "orta soldaki", "ortadaki", "orta sağdaki", "sol alttaki", "alt ortadaki", "sağ alttaki"],
    "de": ["obere linke", "obere mittlere", "obere rechte", "mittlere linke", "mittlere", "mittlere rechte", "untere linke", "untere mittlere", "untere rechte"],
    "ja": ["左上", "上中央", "右上", "左中央", "中央", "右中央", "左下", "下中央", "右下"],
    "ko": ["왼쪽 위", "위쪽 가운데", "오른쪽 위", "왼쪽 가운데", "가운데", "오른쪽 가운데", "왼쪽 아래", "아래쪽 가운데", "오른쪽 아래"],
    "zh": ["左上", "上中", "右上", "左中", "中间", "右中", "左下", "下中", "右下"],
}

TEMPLATES = {
    "fourrow": {
        "point_col": {
            "en": [
                "Drop a disc in column {col}",
                "Click column {col} to drop a disc",
                "Play column {col}",
                "Drop into column {col}",
                "Select the column {col} drop button",
                "Put your disc into column {col}",
            ],
            "tr": [
                "{col}. sütuna taş bırak",
                "Taş bırakmak için {col}. sütuna tıkla",
                "{col}. sütunu oyna",
                "{col}. sütuna bırak",
                "{col}. sütun bırakma düğmesini seç",
                "Taşını {col}. sütuna koy",
            ],
            "de": [
                "Lass eine Scheibe in Spalte {col} fallen",
                "Klick Spalte {col}, um eine Scheibe fallen zu lassen",
                "Spiel Spalte {col}",
                "Lass in Spalte {col} fallen",
                "Wähl den Drop-Button von Spalte {col}",
                "Leg deine Scheibe in Spalte {col}",
            ],
            "ja": [
                "{col}列目にディスクを落とす",
                "{col}列目をクリックしてディスクを落とす",
                "{col}列目に入れる",
                "{col}列目のドロップボタンを選ぶ",
                "ディスクを{col}列目に置く",
            ],
            "ko": [
                "{col}번 열에 디스크를 떨어뜨리세요",
                "{col}번 열을 클릭해 디스크를 놓으세요",
                "{col}번 열에 놓으세요",
                "{col}번 열 드롭 버튼을 선택하세요",
                "디스크를 {col}번 열에 넣으세요",
            ],
            "zh": [
                "在{col}列落下一枚棋子",
                "点击{col}列落子",
                "下在{col}列",
                "选择{col}列的落子按钮",
                "把棋子放进{col}列",
            ],
        },
        "point_cell_empty": {
            "en": [
                "Click the empty cell in column {col} row {row} from the bottom",
                "Select the empty cell at column {col}, row {row} from the bottom",
                "The empty cell in column {col}, row {row} from the bottom",
            ],
            "tr": [
                "{col}. sütun, alttan {row}. sıradaki boş hücreye tıkla",
                "Sütun {col}, alttan {row}. sıradaki hücreyi seç",
                "{col}. sütunda alttan {row}. sıradaki boş hücre",
            ],
            "de": [
                "Klick die leere Zelle in Spalte {col}, Reihe {row} von unten",
                "Wähl die leere Zelle in Spalte {col} Reihe {row} von unten",
                "Die leere Zelle in Spalte {col}, Reihe {row} von unten",
            ],
            "ja": [
                "{col}列の下から{row}段目の空きマスをクリック",
                "{col}列の下から{row}段目の空いているマスを選ぶ",
                "{col}列の下から{row}段目の空きマス",
            ],
            "ko": [
                "{col}열, 아래에서 {row}번째 행의 빈 칸을 클릭하세요",
                "{col}열, 아래에서 {row}번째 행의 빈 칸을 선택하세요",
                "{col}열, 아래에서 {row}번째 행 빈 칸",
            ],
            "zh": [
                "点击第{col}列从下往上第{row}行的空格",
                "选择第{col}列从下往上第{row}行的空格子",
                "第{col}列从下往上第{row}行的空格",
            ],
        },
        "point_cell_disc": {
            "en": [
                "Click the {color} disc in column {col} row {row} from the bottom",
                "Select the {color} disc at column {col}, row {row} from the bottom",
                "The {color} disc in column {col}, row {row} from the bottom",
                "Point to the {color} disc in column {col} row {row} from the bottom",
            ],
            "tr": [
                "{col}. sütun, alttan {row}. sıradaki {color} taşa tıkla",
                "Sütun {col}, alttan {row}. sıradaki {color} taşı seç",
                "{col}. sütunda alttan {row}. sıradaki {color} taş",
            ],
            "de": [
                "Klick die {color} Scheibe in Spalte {col}, Reihe {row} von unten",
                "Wähl die {color} Scheibe in Spalte {col} Reihe {row} von unten",
                "Die {color} Scheibe in Spalte {col}, Reihe {row} von unten",
            ],
            "ja": [
                "{col}列の下から{row}段目の{color}のディスクをクリック",
                "{col}列の下から{row}段目の{color}のディスクを選ぶ",
                "{col}列の下から{row}段目にある{color}のディスク",
            ],
            "ko": [
                "{col}열, 아래에서 {row}번째 행의 {color} 디스크를 클릭하세요",
                "{col}열, 아래에서 {row}번째 행의 {color} 디스크를 선택하세요",
                "{col}열, 아래에서 {row}번째 행에 있는 {color} 디스크",
            ],
            "zh": [
                "点击第{col}列从下往上第{row}行的{color}棋子",
                "选择第{col}列从下往上第{row}行的{color}棋子",
                "第{col}列从下往上第{row}行的{color}棋子",
            ],
        },
        "box_line": {
            "en": [
                "Draw a box around the winning line",
                "Box the winning line",
                "Select the winning line",
                "Highlight the winning line",
                "Mark the winning discs",
            ],
            "tr": [
                "Kazanan hattı bir kutuya al",
                "Kazanan çizgiyi kutula",
                "Kazanan hattı seç",
                "Kazanan hattı vurgula",
                "Kazanan taşları işaretle",
            ],
            "de": [
                "Ziehe einen Kasten um die Gewinnlinie",
                "Markiere die Gewinnlinie mit einem Kasten",
                "Wähl die Gewinnlinie aus",
                "Hebe die Gewinnlinie hervor",
                "Markiere die Gewinnscheiben",
            ],
            "ja": [
                "勝利ラインを枠で囲む",
                "勝利ラインを選ぶ",
                "勝利ラインをハイライトする",
                "勝った4枚を囲む",
            ],
            "ko": [
                "승리 라인을 상자로 표시하세요",
                "승리 라인을 선택하세요",
                "승리 라인을 강조하세요",
                "이긴 네 개를 표시하세요",
            ],
            "zh": [
                "用框标出获胜连线",
                "框出获胜的那条线",
                "选择获胜连线",
                "高亮获胜连线",
            ],
        },
    },
    "sticks": {
        "point_stick": {
            "en": [
                "Click the {ord_stick} stick in the {ord_row} row",
                "Select the {ord_stick} stick in row {row}",
                "The {ord_stick} stick of the {ord_row} row",
                "Point to stick {stick} in row {row}",
            ],
            "tr": [
                "{ord_row} sıradaki {ord_stick} çubuğa tıkla",
                "{row}. sıradaki {ord_stick} çubuğu seç",
                "{ord_row} sıranın {ord_stick} çubuğu",
            ],
            "de": [
                "Klick den {ord_stick} Stab in Reihe {row}",
                "Wähl den {ord_stick} Stab in der {ord_row} Reihe",
                "Nimm den {ord_stick} Stab in Reihe {row}",
            ],
            "ja": [
                "{ord_row}の{ord_stick}の棒をクリック",
                "{ord_row}の{ord_stick}の棒を選ぶ",
                "{row}行目の{stick}本目の棒",
            ],
            "ko": [
                "{ord_row} {ord_stick} 막대를 클릭하세요",
                "{ord_row} {ord_stick} 막대를 선택하세요",
                "{row}번째 줄의 {stick}번째 막대",
            ],
            "zh": [
                "点击{ord_row}的{ord_stick}棍子",
                "选择{ord_row}的{ord_stick}棍子",
                "{ord_row}的{ord_stick}棍子",
            ],
        },
        "point_row": {
            "en": [
                "Click the {ord_row} row",
                "Select row {row}",
                "The {ord_row} row of sticks",
                "Choose the {ord_row} row",
            ],
            "tr": [
                "{ord_row} sırayı seç",
                "{row}. sıraya tıkla",
                "{ord_row} sıradaki çubuklar",
            ],
            "de": [
                "Wähl die {ord_row} Reihe",
                "Klick Reihe {row}",
                "Die {ord_row} Reihe Stäbe",
            ],
            "ja": [
                "{ord_row}を選ぶ",
                "{row}行目をクリック",
                "{ord_row}の棒の列",
            ],
            "ko": [
                "{ord_row}을 선택하세요",
                "{row}번째 줄을 클릭하세요",
                "{ord_row} 막대 줄",
            ],
            "zh": [
                "选择{ord_row}",
                "点击{ord_row}",
                "{ord_row}的整排棍子",
            ],
        },
        "box_row": {
            "en": [
                "Draw a box around the whole {ord_row} row of sticks",
                "Box the entire {ord_row} row",
                "Select all sticks in the {ord_row} row",
                "Highlight the {ord_row} row",
            ],
            "tr": [
                "{ord_row} sıradaki tüm çubukları kutuya al",
                "Bütün {ord_row} sırayı kutula",
                "{ord_row} sıradaki çubukların hepsini seç",
            ],
            "de": [
                "Ziehe einen Kasten um die ganze {ord_row} Reihe",
                "Markiere die gesamte {ord_row} Reihe mit einem Kasten",
                "Wähl alle Stäbe in der {ord_row} Reihe aus",
            ],
            "ja": [
                "{ord_row}の棒全部を枠で囲む",
                "{ord_row}全体を選ぶ",
                "{ord_row}のすべての棒を選択",
            ],
            "ko": [
                "{ord_row}의 막대 전체를 상자로 표시하세요",
                "{ord_row} 전체를 선택하세요",
                "{ord_row}의 모든 막대를 선택하세요",
            ],
            "zh": [
                "把{ord_row}的所有棍子框起来",
                "选择{ord_row}的全部棍子",
                "框出{ord_row}整行",
            ],
        },
    },
    "three": {
        "point_cell_empty": {
            "en": [
                "Click the empty cell in row {row} column {col}",
                "Select the empty {cell} cell",
                "The empty cell at row {row}, column {col}",
                "Play your mark in row {row} column {col}",
            ],
            "tr": [
                "{row}. sıra {col}. sütundaki boş hücreye tıkla",
                "{cell} boş hücreyi seç",
                "İşaretini {row}. sıra {col}. sütuna koy",
            ],
            "de": [
                "Klick die leere Zelle in Reihe {row}, Spalte {col}",
                "Wähl die leere {cell} Zelle",
                "Setz dein Zeichen in Reihe {row}, Spalte {col}",
            ],
            "ja": [
                "{row}行{col}列の空きマスをクリック",
                "{cell}の空きマスを選ぶ",
                "{row}行{col}列にマークを置く",
            ],
            "ko": [
                "{row}행 {col}열의 빈 칸을 클릭하세요",
                "{cell} 빈 칸을 선택하세요",
                "{row}행 {col}열에 표시를 놓으세요",
            ],
            "zh": [
                "点击第{row}行第{col}列的空格",
                "选择{cell}的空格",
                "在第{row}行第{col}列落子",
            ],
        },
        "point_mark": {
            "en": [
                "Click the {mark} in row {row} column {col}",
                "Select the {mark} in the {cell} cell",
                "The {mark} at row {row}, column {col}",
            ],
            "tr": [
                "{row}. sıra {col}. sütundaki {mark} işaretine tıkla",
                "{cell} {mark} işaretini seç",
                "{row}. sıra {col}. sütundaki {mark}",
            ],
            "de": [
                "Klick das {mark} in Reihe {row}, Spalte {col}",
                "Wähl das {mark} in Reihe {row} Spalte {col}",
                "Das {mark} in Reihe {row}, Spalte {col}",
            ],
            "ja": [
                "{row}行{col}列の{mark}をクリック",
                "{cell}の{mark}を選ぶ",
                "{row}行{col}列にある{mark}",
            ],
            "ko": [
                "{row}행 {col}열의 {mark}를 클릭하세요",
                "{cell} {mark}를 선택하세요",
                "{row}행 {col}열에 있는 {mark}",
            ],
            "zh": [
                "点击第{row}行第{col}列的{mark}",
                "选择{cell}的{mark}",
                "第{row}行第{col}列的{mark}",
            ],
        },
        "box_line": {
            "en": [
                "Draw a box around the winning line",
                "Box the winning line",
                "Select the winning line",
                "Highlight the three winning marks",
            ],
            "tr": [
                "Kazanan hattı bir kutuya al",
                "Kazanan çizgiyi kutula",
                "Kazanan hattı seç",
                "Kazanan üç işareti vurgula",
            ],
            "de": [
                "Ziehe einen Kasten um die Gewinnlinie",
                "Markiere die Gewinnlinie mit einem Kasten",
                "Wähl die Gewinnlinie aus",
                "Hebe die drei Gewinnzeichen hervor",
            ],
            "ja": [
                "勝利ラインを枠で囲む",
                "勝利ラインを選ぶ",
                "勝った3つのマークをハイライトする",
                "勝利ラインに印をつける",
            ],
            "ko": [
                "승리 라인을 상자로 표시하세요",
                "승리 라인을 선택하세요",
                "이긴 세 표시를 강조하세요",
                "승리 라인에 표시하세요",
            ],
            "zh": [
                "用框标出获胜连线",
                "框出获胜的那条线",
                "选择获胜连线",
                "高亮获胜的三个棋子",
            ],
        },
    },
    "mines": {
        "point_cell": {
            "en": [
                "Click the cell at row {row}, column {col}",
                "Select the cell in row {row}, column {col}",
                "The cell at row {row}, column {col}",
                "Point to the cell in row {row}, column {col}",
            ],
            "tr": [
                "{row}. sıra {col}. sütundaki hücreye tıkla",
                "Sıra {row}, sütun {col} hücresini seç",
                "{row}. sıradaki {col}. sütun hücresi",
            ],
            "de": [
                "Klick die Zelle in Reihe {row}, Spalte {col}",
                "Wähl die Zelle in Reihe {row}, Spalte {col}",
                "Die Zelle in Reihe {row}, Spalte {col}",
            ],
            "ja": [
                "{row}行{col}列のマスをクリック",
                "{row}行{col}列のマスを選ぶ",
                "{row}行{col}列のマス",
            ],
            "ko": [
                "{row}행 {col}열의 칸을 클릭하세요",
                "{row}행 {col}열의 칸을 선택하세요",
                "{row}행 {col}열 칸",
            ],
            "zh": [
                "点击第{row}行第{col}列的格子",
                "选择第{row}行第{col}列的格子",
                "第{row}行第{col}列的格子",
            ],
        },
        "point_number": {
            "en": [
                "Click the cell showing {n}",
                "Select the cell showing {n}",
                "The cell that shows {n}",
                "Point to the cell showing the number {n}",
            ],
            "tr": [
                "{n} sayısını gösteren hücreye tıkla",
                "{n} gösteren hücreyi seç",
                "{n} sayısını gösteren hücre",
            ],
            "de": [
                "Klick die Zelle mit der {n}",
                "Wähl die Zelle mit der Zahl {n}",
                "Die Zelle mit der {n}",
            ],
            "ja": [
                "{n}と表示されているマスをクリック",
                "{n}のマスを選ぶ",
                "数字{n}のマス",
            ],
            "ko": [
                "{n}이 표시된 칸을 클릭하세요",
                "{n}가 보이는 칸을 선택하세요",
                "숫자 {n} 칸",
            ],
            "zh": [
                "点击显示{n}的格子",
                "选择显示数字{n}的格子",
                "显示{n}的格子",
            ],
        },
        "point_restart": {
            "en": [
                "Click the restart button",
                "Click the new game button",
                "The restart button",
                "Select the new game button",
            ],
            "tr": [
                "Yeniden başlat düğmesine tıkla",
                "Yeni oyun düğmesini seç",
                "Yeniden başlat düğmesi",
            ],
            "de": [
                "Klick den Neustart-Knopf",
                "Wähl den Neuen-Spiel-Knopf",
                "Der Neustart-Knopf",
            ],
            "ja": [
                "やり直しボタンをクリック",
                "新しいゲームボタンを選ぶ",
                "リスタートボタン",
            ],
            "ko": [
                "다시 시작 버튼을 클릭하세요",
                "새 게임 버튼을 선택하세요",
                "다시 시작 버튼",
            ],
            "zh": [
                "点击重新开始按钮",
                "选择新游戏按钮",
                "重新开始按钮",
            ],
        },
        "point_counter": {
            "en": [
                "Click the mine counter",
                "Select the mine counter",
                "The mine counter",
                "Point to the mine counter",
            ],
            "tr": [
                "Mayın sayacına tıkla",
                "Mayın sayacını seç",
                "Mayın sayacı",
            ],
            "de": [
                "Klick den Minenzähler",
                "Wähl den Minenzähler",
                "Der Minenzähler",
            ],
            "ja": [
                "地雷カウンターをクリック",
                "地雷カウンターを選ぶ",
                "地雷の残数表示",
            ],
            "ko": [
                "지뢰 카운터를 클릭하세요",
                "지뢰 카운터를 선택하세요",
                "지뢰 카운터",
            ],
            "zh": [
                "点击地雷计数器",
                "选择地雷计数器",
                "地雷计数器",
            ],
        },
        "box_block": {
            "en": [
                "Draw a box around the 3 x 3 block around the cell showing {n}",
                "Box the 3 x 3 block around the cell showing {n}",
                "Select the 3 x 3 area centered on the cell showing {n}",
                "Highlight the 3 x 3 block around the {n}",
            ],
            "tr": [
                "{n} sayısını gösteren hücrenin etrafındaki 3 x 3 bloğu kutula",
                "{n} gösteren hücreyi ortalayan 3 x 3 alanı seç",
                "{n} hücresinin çevresindeki 3 x 3 bloğu vurgula",
            ],
            "de": [
                "Ziehe einen Kasten um den 3 x 3 Block um die Zelle mit der {n}",
                "Wähl den 3 x 3 Bereich um die Zelle mit der {n} aus",
                "Markiere den 3 x 3 Block um die {n}",
            ],
            "ja": [
                "{n}のマスの周りの3 x 3ブロックを枠で囲む",
                "{n}のマスを中心とする3 x 3の範囲を選ぶ",
                "{n}の周りの3 x 3ブロックをハイライトする",
            ],
            "ko": [
                "{n} 칸 주변의 3 x 3 블록을 상자로 표시하세요",
                "{n} 칸을 중심으로 한 3 x 3 영역을 선택하세요",
                "{n} 주변 3 x 3 블록을 강조하세요",
            ],
            "zh": [
                "用框标出显示{n}的格子周围的3 x 3区块",
                "选择以显示{n}的格子为中心的3 x 3区域",
                "框出{n}周围的3 x 3区块",
            ],
        },
        "box_row": {
            "en": [
                "Draw a box around row {row} of the board",
                "Box the entire {ord_row} row",
                "Select row {row} of the board",
                "Highlight the {ord_row} row",
            ],
            "tr": [
                "Tahtanın {ord_row} sırasını kutula",
                "{ord_row} sırayı seç",
                "{ord_row} sıradaki tüm hücreleri vurgula",
            ],
            "de": [
                "Ziehe einen Kasten um Reihe {row} des Feldes",
                "Wähl die {ord_row} Reihe aus",
                "Markiere die gesamte {ord_row} Reihe",
            ],
            "ja": [
                "盤面の{ord_row}を枠で囲む",
                "{ord_row}を選ぶ",
                "{ord_row}全体をハイライトする",
            ],
            "ko": [
                "보드의 {ord_row}을 상자로 표시하세요",
                "{ord_row}을 선택하세요",
                "{ord_row} 전체를 강조하세요",
            ],
            "zh": [
                "用框标出棋盘的{ord_row}",
                "选择{ord_row}",
                "框出{ord_row}整行",
            ],
        },
        "absent_flag": {
            "en": [
                "Click the flag in row {row}",
                "Select the flag in the {ord_row} row",
                "The flag in row {row}",
            ],
            "tr": [
                "{row}. sıradaki bayrağa tıkla",
                "{ord_row} sıradaki bayrağı seç",
                "{ord_row} sıradaki bayrak",
            ],
            "de": [
                "Klick die Fahne in Reihe {row}",
                "Wähl die Fahne in der {ord_row} Reihe",
                "Die Fahne in Reihe {row}",
            ],
            "ja": [
                "{row}行目の旗をクリック",
                "{ord_row}の旗を選ぶ",
                "{ord_row}の旗",
            ],
            "ko": [
                "{row}행의 깃발을 클릭하세요",
                "{ord_row}의 깃발을 선택하세요",
                "{ord_row}의 깃발",
            ],
            "zh": [
                "点击第{row}行的旗子",
                "选择{ord_row}的旗子",
                "{ord_row}的旗子",
            ],
        },
        "play_safe": {
            "en": [
                "Reveal a cell that is certainly safe",
                "Open a cell that cannot be a mine",
                "Click a covered cell that is certainly safe",
                "Reveal one of the cells that are certainly safe",
                "Open a cell that is definitely not a mine",
            ],
            "tr": [
                "Kesinlikle güvenli bir hücreyi aç",
                "Mayın olamayacak bir hücreyi aç",
                "Kesin güvenli kapalı bir hücreye tıkla",
                "Kesinlikle güvenli hücrelerden birini aç",
            ],
            "de": [
                "Decke ein Feld auf, das sicher keine Mine ist",
                "Decke ein sicher freies Feld auf",
                "Klick ein verdecktes Feld, das sicher frei ist",
                "Decke eines der sicher freien Felder auf",
            ],
            "ja": [
                "確実に安全なマスを開く",
                "地雷でないことが確かなマスを開く",
                "安全なマスをクリック",
                "確実に安全なマスのどれかを開く",
            ],
            "ko": [
                "확실히 안전한 칸을 여세요",
                "지뢰가 아님이 확실한 칸을 여세요",
                "안전한 덮인 칸을 클릭하세요",
                "확실히 안전한 칸 중 하나를 여세요",
            ],
            "zh": [
                "翻开一个确定安全的格子",
                "打开一个一定不是地雷的格子",
                "点击一个确定安全的格子",
                "翻开所有确定安全的格子中的一个",
            ],
        },
        "play_mine": {
            "en": [
                "Flag a cell that is certainly a mine",
                "Mark a cell that must be a mine",
                "Flag one of the cells that are certainly mines",
                "Mark a covered cell that is definitely a mine",
                "Place a flag on a certain mine",
            ],
            "tr": [
                "Kesinlikle mayın olan bir hücreyi işaretle",
                "Mayın olması kesin bir hücreyi işaretle",
                "Kesin mayınlardan birine bayrak koy",
                "Kesin bir mayına bayrak koy",
            ],
            "de": [
                "Markiere ein Feld, das sicher eine Mine ist",
                "Setz eine Fahne auf eine sichere Mine",
                "Markiere eines der Felder, die sicher Minen sind",
                "Setz eine Fahne auf ein Feld, das bestimmt eine Mine ist",
            ],
            "ja": [
                "確実に地雷のマスに旗を立てる",
                "地雷が確定しているマスを旗で示す",
                "確実な地雷のどれかに旗を立てる",
                "地雷のマスに旗を立てる",
            ],
            "ko": [
                "확실히 지뢰인 칸에 깃발을 꽂으세요",
                "지뢰가 확실한 칸을 표시하세요",
                "확실한 지뢰 중 하나에 깃발을 꽂으세요",
                "지뢰인 칸에 깃발을 꽂으세요",
            ],
            "zh": [
                "给一个确定是地雷的格子插旗",
                "标记一个一定是地雷的格子",
                "给所有确定的地雷中的一个插旗",
                "在确定的雷上插旗",
            ],
        },
    },
}

PLAY = {
    "en": [
        "Make the best move",
        "Play the best move",
        "Click the best move",
        "Choose the strongest move",
        "Find the best move and click it",
        "What is the best move here?",
    ],
    "tr": [
        "En iyi hamleyi yap",
        "En iyi hamleyi oyna",
        "En iyi hamleye tıkla",
        "En güçlü hamleyi seç",
        "En iyi hamleyi bul ve tıkla",
        "Burada en iyi hamle nedir?",
    ],
    "de": [
        "Mach den besten Zug",
        "Spiel den besten Zug",
        "Klick den besten Zug",
        "Wähl den stärksten Zug",
        "Finde den besten Zug und klick ihn",
        "Was ist hier der beste Zug?",
    ],
    "ja": [
        "最善の手を選んでください",
        "最善の手を打つ",
        "最善の手をクリック",
        "最も強い手を選ぶ",
        "最善の手を見つけてクリック",
        "ここでの最善の手は？",
    ],
    "ko": [
        "최선의 수를 두세요",
        "최선의 수를 선택하세요",
        "최선의 수를 클릭하세요",
        "가장 강한 수를 고르세요",
        "최선의 수를 찾아 클릭하세요",
        "여기서 최선의 수는 무엇인가요?",
    ],
    "zh": [
        "走出最佳的一步",
        "选择最佳走法",
        "点击最佳的一步",
        "选出最强的走法",
        "找到最佳的一步并点击",
        "这里最佳的一步是什么？",
    ],
}

# Absent items reuse the matching point families; the generator only picks
# targets that are not on the board. Mines also uses the absent_flag family.
ABSENT_FAMILY = {
    "fourrow": "point_cell_disc",
    "sticks": "point_stick",
    "three": "point_mark",
    "mines": "point_number",
}


def fields(lang: str, *, col: int = 0, row: int = 0, stick: int = 0, player: int = 1, cell: int = 0, n: int = 0) -> dict:
    """Placeholder values for one instruction, all 1-based where applicable."""
    return {
        "col": col,
        "row": row,
        "stick": stick,
        "ord_row": ORD_ROWS[lang][row - 1] if row else "",
        "ord_stick": ORD_STICKS[lang][stick - 1] if stick else "",
        "color": COLORS[lang][player],
        "mark": MARKS[player],
        "cell": CELLS[lang][cell - 1] if cell else "",
        "n": n,
    }


def pick(rng: random.Random, game: str, family: str, lang: str, **kwargs) -> str:
    template = rng.choice(TEMPLATES[game][family][lang])
    return template.format(**fields(lang, **kwargs))
