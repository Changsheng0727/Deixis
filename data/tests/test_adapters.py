from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from data.adapters import (
    agentnet,
    android_control,
    android_control_curated,
    aria_ui,
    autogui,
    cagui,
    click_100k,
    dragon,
    groundcua,
    grounding_anything,
    gta1_grounding,
    gui_drag,
    gui_odyssey,
    hcompany_trajectories,
    jedi,
    omniact,
    os_atlas,
    os_genesis_mobile,
    rico_refexp,
    rico_widget,
    scalecua,
    showui_desktop,
    videogui_action,
    waveui,
)
from data.adapters.base import Context


def context(source: str, wh: tuple[int, int] = (1000, 800)) -> Context:
    return Context(source, "owner/repo", "a" * 40, image_wh=wh)


def one(module, raw, source: str = "source", wh: tuple[int, int] = (1000, 800)):
    result = list(module.adapt(raw, context(source, wh)))
    assert result
    item = result[0]
    assert set(item) >= {
        "id",
        "source",
        "image_ref",
        "image_wh",
        "instruction",
        "bbox_xyxy",
        "point",
        "drag_start",
        "drag_end",
        "action",
        "app",
        "platform",
        "lang",
    }
    return item


def png_bytes() -> bytes:
    handle = io.BytesIO()
    Image.new("RGB", (1000, 800), "white").save(handle, format="PNG")
    return handle.getvalue()


def test_os_atlas():
    item = one(
        os_atlas,
        {"img_filename": "screen.png", "elements": [{"instruction": "Save", "bbox": [0.1, 0.2, 0.3, 0.4]}]},
    )
    assert item["bbox_xyxy"] == [100.0, 160.0, 300.0, 320.0]


def test_jedi():
    item = one(
        jedi,
        {
            "image": "screen.png",
            "conversations": [
                {"from": "system", "value": "The screen's resolution is 1000x800."},
                {"from": "human", "value": "<image>\nClick Save"},
                {
                    "from": "gpt",
                    "value": '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[30,40]}}</tool_call>',
                },
            ],
        },
    )
    assert item["point"] == [30.0, 40.0]


def test_jedi_grounding_box_formats():
    for answer in ("(10, 20, 30, 40)", "x=10 y=20 w=30 h=40", "10,20,30,40", "x,y,w,h: 10,20,30,40"):
        item = one(
            jedi,
            {
                "image": "screen.png",
                "conversations": [
                    {"from": "human", "value": "<image>\nClick Save"},
                    {"from": "gpt", "value": answer},
                ],
            },
        )
        assert item["bbox_xyxy"] == [10.0, 20.0, 40.0, 60.0]


def jedi_raw(human: str, gpt: str = "(877.2112, 103.8411, 36.4761, 34.6795)"):
    return {
        "image": "screen.png",
        "conversations": [
            {"from": "system", "value": "The screen's resolution is 1000x800."},
            {"from": "human", "value": "<image>\n" + human},
            {"from": "gpt", "value": gpt},
        ],
    }


def test_jedi_template_turn_yields_short_click_and_describe_ground():
    human = (
        "Location and arrangement of this This is a button, specifically a menu button, often referred to as a "
        "'hamburger menu' due to its icon design.:\nThe button is located in the top-right corner of the terminal "
        "window, directly to the right of the search icon and to the left of the minimize button. It is part of the "
        "title bar, which runs horizontally across the top of the terminal window."
    )
    results = list(jedi.adapt(jedi_raw(human), context("jedi")))
    assert len(results) == 2
    click, describe = results
    assert click["action"] == "click"
    assert click["instruction"] == (
        "a button, specifically a menu button, often referred to as a 'hamburger menu' due to its icon design."
    )
    assert describe["action"] == "describe_ground"
    assert describe["instruction"].startswith("Location and arrangement of this button, specifically a menu button,")
    assert "this This" not in describe["instruction"]
    assert click["bbox_xyxy"] == describe["bbox_xyxy"] == [877.2112, 103.8411, 877.2112 + 36.4761, 103.8411 + 34.6795]


def test_jedi_element_sentence_yields_short_click():
    human = (
        "The visual attributes of this The element is an application launcher icon, which is a type of button used "
        "to start applications from the desktop environment. are:\nThe element is a circular icon with a multicolored "
        "design. It features a blue circle at the center, surrounded by three segments in red, green, and yellow, "
        "forming a pinwheel pattern. This design is distinctive and easily recognizable as a logo."
    )
    results = list(jedi.adapt(jedi_raw(human), context("jedi")))
    assert len(results) == 2
    assert results[0]["instruction"] == (
        "an application launcher icon, which is a type of button used to start applications from the desktop "
        "environment."
    )
    assert results[1]["action"] == "describe_ground"
    assert "this The element" not in results[1]["instruction"]


def test_jedi_label_only_turn_uses_label_as_instruction():
    human = (
        "The role of this Button:\nThe primary function of this element is to maximize the terminal window. When "
        "clicked, it expands the window to fill the entire screen."
    )
    results = list(jedi.adapt(jedi_raw(human, "x=970.9635 y=108.064 w=26.4848 h=27.1904"), context("jedi")))
    assert len(results) == 1
    assert results[0]["action"] == "click"
    assert results[0]["instruction"] == "Button"


def test_jedi_long_turn_without_short_form_keeps_only_describe_ground():
    human = (
        "The element is situated in the top section of the panel, which is on the right side of the interface. "
        "It appears next to a series of formatting controls and alignment options available to the user. " * 3
    )
    results = list(jedi.adapt(jedi_raw(human), context("jedi")))
    assert len(results) == 1
    assert results[0]["action"] == "describe_ground"
    assert results[0]["instruction"] == human.strip()


def test_jedi_plain_short_instruction_stays_a_single_click():
    results = list(jedi.adapt(jedi_raw("Click Save", "(30, 40, 10, 10)"), context("jedi")))
    assert len(results) == 1
    assert results[0]["action"] == "click"
    assert results[0]["instruction"] == "Click Save"


def test_agentnet():
    item = one(
        agentnet,
        {
            "task_id": "task",
            "traj": [
                {
                    "index": 0,
                    "image": "screen.png",
                    "value": {
                        "action": "Click Save",
                        "code": "pyautogui.click(x=0.25, y=0.5)",
                        "last_step_correct": True,
                        "last_step_redundant": False,
                    },
                }
            ],
        },
    )
    assert item["point"] == [250.0, 400.0]


def test_aria_ui():
    item = one(
        aria_ui,
        {
            "img_file": "screen.png",
            "elements": [
                {
                    "id": "1",
                    "position (top-left x&y)": [10, 20],
                    "size (w&h)": [30, 40],
                    "instructions": ["Click Save"],
                }
            ],
        },
    )
    assert item["bbox_xyxy"] == [10.0, 20.0, 40.0, 60.0]


def test_groundcua():
    item = one(
        groundcua,
        {"image_path": "App/screen.png", "bbox": [1, 2, 3, 4], "text": "save", "id": "item"},
    )
    assert item["app"] == "App"


def test_cagui():
    item = one(
        cagui,
        {
            "task": "bbox2function",
            "image": "grounding_eval/dataset/images/0.jpeg",
            "id": 0,
            "abs_position": "<1061, 2424, 1159, 2522>",
            "rel_position": "<0.8696721311475409, 0.8938053097345132, 0.95, 0.9299410029498525>",
            "text": "UI元素是一个菜单按钮。",
        },
        wh=None,
    )
    assert item["bbox_xyxy"] == [1061.0, 2424.0, 1159.0, 2522.0]
    assert item["image_wh"] == [1220, 2712]
    assert item["lang"] == "zh"
    assert item["image_ref"].endswith("CAGUI_grounding/images/cap/0.jpeg")


def test_cagui_skips_ocr_rows():
    results = list(
        cagui.adapt(
            {
                "task": "bbox2text",
                "image": "grounding_eval/dataset/images/ocr/0.jpeg",
                "id": 0,
                "abs_position": "<1056, 262, 1217, 328>",
                "rel_position": "<0.8543689320388349, 0.09790732436472346, 0.9846278317152104, 0.12257100149476831>",
                "text": "一念緂头像",
            },
            context("cagui", None),
        )
    )
    assert results == []


def test_click_100k():
    item = one(
        click_100k,
        {
            "image_path": "screen.png",
            "images": [{"bytes": png_bytes()}],
            "easyr1_prompt": "Locate it\n<image>\nTap on Save",
            "bbox": [1, 2, 30, 40],
            "image_width": 1000,
            "image_height": 800,
        },
    )
    assert item["instruction"] == "Save"


def test_videogui_action_click():
    item = one(
        videogui_action,
        {
            "app": "StableDiffusion",
            "screenshot_start": {"bytes": png_bytes()},
            "action_type": "Click",
            "action_narration": "Click on More options of Product Type",
            "start_position": [2291, 564],
            "end_position": [2291, 564],
            "scroll_value": 0.0,
        },
        wh=(3840, 2160),
    )
    assert item["point"] == [2291.0, 564.0]
    assert item["action"] == "click"
    assert item["app"] == "StableDiffusion"


def test_videogui_action_drag():
    item = one(
        videogui_action,
        {
            "app": "Photoshop",
            "screenshot_start": {"bytes": png_bytes()},
            "action_type": "Drag",
            "action_narration": "Drag cursor from s of strong to n of rain",
            "start_position": [339, 878],
            "end_position": [345, 806],
            "scroll_value": 0.0,
        },
        wh=(3840, 2160),
    )
    assert item["drag_start"] == [339.0, 878.0]
    assert item["drag_end"] == [345.0, 806.0]
    assert item["action"] == "drag"


def test_videogui_action_skips_type_and_scroll():
    for action_type in ("Type", "scroll"):
        results = list(
            videogui_action.adapt(
                {
                    "app": "Photoshop",
                    "action_type": action_type,
                    "action_narration": "Key board Type natural scene",
                    "start_position": [-1, -1],
                    "end_position": [-1, -1],
                },
                context("videogui_action", (3840, 2160)),
            )
        )
        assert results == [], action_type


def test_waveui():
    item = one(
        waveui,
        {
            "image": {"bytes": png_bytes()},
            "instruction": "StaticText, link",
            "bbox": [1023.0, 55.0, 1092.0, 75.0],
            "resolution": [1280, 720],
            "source": "webui",
            "platform": "web",
            "name": "about us button",
            "description": "Text link with the words 'About Us'",
            "language": "German",
        },
        wh=(1280, 720),
    )
    assert item["instruction"] == "about us button"
    assert item["bbox_xyxy"] == [1023.0, 55.0, 1092.0, 75.0]
    assert item["platform"] == "web"
    assert item["lang"] == "de"


def test_waveui_falls_back_to_description_and_resolution():
    item = one(
        waveui,
        {
            "bbox": [33.0, 529.0, 544.5, 628.0],
            "resolution": [810, 1555],
            "platform": "mobile",
            "description": "A dark grey rectangular button with a yellow bell icon.",
            "language": None,
        },
        wh=None,
    )
    assert item["instruction"] == "A dark grey rectangular button with a yellow bell icon."
    assert item["image_wh"] == [810, 1555]
    assert item["lang"] == "en"


def test_showui_desktop_scales_normalized_box():
    item = one(
        showui_desktop,
        {
            "image_url": "screenshots/message/screen_1.png",
            "image": {"bytes": png_bytes()},
            "instruction": "Read confirmation message from Ash.",
            "bbox": [0.0056547620333731174, 0.08809524029493332, 0.18363095819950104, 0.1495238095521927],
            "point": [0.0946, 0.1188],
            "type": "situational",
        },
        wh=(3360, 2100),
    )
    assert item["bbox_xyxy"] == pytest.approx([19.0, 185.0, 617.0, 314.0], abs=0.01)
    assert item["point"] is None
    assert item["platform"] == "desktop"


def test_scalecua():
    item = one(
        scalecua,
        {
            "image": "screen.png",
            "width": 1000,
            "height": 800,
            "conversations": [
                {"from": "human", "value": "<image>\nClick Save"},
                {"from": "gpt", "value": "<action>click(x=0.2, y=0.5)</action>"},
            ],
        },
    )
    assert item["point"] == [200.0, 400.0]


def test_scalecua_platform_comes_from_the_annotation_filename():
    from pathlib import Path

    ctx = Context(
        "scalecua",
        "owner/repo",
        "a" * 40,
        raw_path=Path("annotations/data_20250421_Android_action_grounding_20250429.jsonl"),
    )
    records = list(
        scalecua.adapt(
            {
                "image": "Alipay/Cycle_0_Iter_0/images/screenshot-4-before.png",
                "width": 1080,
                "height": 2340,
                "conversations": [
                    {"from": "human", "value": "<image>\nClick Save"},
                    {"from": "gpt", "value": "<action>click(x=0.2, y=0.5)</action>"},
                ],
            },
            ctx,
        )
    )
    assert len(records) == 1
    assert records[0]["image_ref"].endswith("Alipay/Cycle_0_Iter_0/images/screenshot-4-before.png")
    assert records[0]["platform"] == "android"


def test_scalecua_internvl_box_record():
    item = one(
        scalecua,
        {
            "image": "files/files_abc/images/step_2.png",
            "width": 1920,
            "height": 1080,
            "conversations": [
                {
                    "from": "human",
                    "value": "<image>\nIdentify the object described as <ref>the close button</ref> and generate its corresponding bbox.",
                },
                {"from": "gpt", "value": "<ref>the close button</ref><box>[[790, 179, 808, 222]]</box>"},
            ],
        },
    )
    assert item["bbox_xyxy"] == [790.0, 179.0, 808.0, 222.0]
    assert item["point"] is None
    assert item["instruction"] == "the close button"


def test_scalecua_iter_records_resolves_images_by_path_suffix(tmp_path, capsys):
    from pathlib import Path

    from PIL import Image

    annotation = tmp_path / "annotations/data_20250310_windows_action_grounding_x.jsonl"
    annotation.parent.mkdir(parents=True)
    members = {
        "data/data_20250310/windows/images/calculator/s1/images/before_screenshot_2.png": (
            "calculator/s1/images/before_screenshot_2.png"
        ),
        "data/data_20250310/windows/images/excel/s2/images/before_screenshot_9.png": (
            "excel/s2/images/before_screenshot_9.png"
        ),
    }
    lines = []
    for index, image in enumerate(members.values()):
        lines.append(
            json.dumps(
                {
                    "image": image,
                    "width": 1000,
                    "height": 800,
                    "conversations": [
                        {"from": "human", "value": f"<image>\nClick item {index}"},
                        {"from": "gpt", "value": "<action>click(x=0.2, y=0.5)</action>"},
                    ],
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "image": "missing/app/images/nope.png",
                "width": 1000,
                "height": 800,
                "conversations": [
                    {"from": "human", "value": "<image>\nClick nothing"},
                    {"from": "gpt", "value": "<action>click(x=0.1, y=0.1)</action>"},
                ],
            }
        )
    )
    annotation.write_text("\n".join(lines) + "\n")
    for member in members:
        target = tmp_path / member
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1000, 800), "white").save(target)
    records = list(scalecua.iter_records(tmp_path, Context("scalecua", "owner/repo", "a" * 40, root=tmp_path)))
    assert len(records) == 2
    assert {record["platform"] for record in records} == {"windows"}
    assert records[0]["image_ref"].endswith(
        "data/data_20250310/windows/images/calculator/s1/images/before_screenshot_2.png"
    )
    assert all(Path(record["_image_path"]).is_file() for record in records)
    assert "dropped 1 records" in capsys.readouterr().out


def test_autogui():
    item = one(
        autogui,
        {
            "image": {"bytes": png_bytes()},
            "image_id": "image",
            "unnormalized_box": [1, 2, 30, 40],
            "func": "Saves the document",
            "image_size": "1000x800",
            "device": "desktop",
            "source": "App",
        },
    )
    assert item["action"] == "explain"


def test_dragon():
    item = one(
        dragon,
        {
            "image_id": "image",
            "domain": "slider",
            "intent": "Move the slider",
            "start_bbox": [0, 0, 10, 10],
            "end_bbox": [20, 20, 30, 30],
        },
    )
    assert item["drag_start"] == [5.0, 5.0]


def test_grounding_anything_click_and_drag():
    click = one(
        grounding_anything,
        {
            "prompt": "Right-click the promotional banner.",
            "response": "I will right-click its center.\n\n```python\npyautogui.click(x=x1, y=y1, clicks=1, button='right')\n```",
            "coordinate_map": {"x1": 537.25, "y1": 199.0, "x2": None, "y2": None},
            "abs": True,
            "file_name": "screen.jpg",
        },
        wh=(1500, 2663),
    )
    assert click["point"] == [537.25, 199.0]
    assert click["action"] == "click"

    drag = one(
        grounding_anything,
        {
            "prompt": "Drag the star slightly down and to the right.",
            "response": "```python\npyautogui.moveTo(x=x1, y=y1)\npyautogui.dragTo(x=x2, y=y2, duration=0.2)\n```",
            "coordinate_map": {"x1": 645.0, "y1": 1082.0, "x2": 675.0, "y2": 1112.0},
            "abs": True,
            "file_name": "screen.png",
        },
        wh=(949, 1432),
    )
    assert drag["drag_start"] == [645.0, 1082.0]
    assert drag["drag_end"] == [675.0, 1112.0]
    assert drag["action"] == "drag"


def test_grounding_anything_skips_other_code():
    results = list(
        grounding_anything.adapt(
            {
                "prompt": "Type hello.",
                "response": "```python\npyautogui.typewrite('hello')\n```",
                "coordinate_map": {"x1": 10.0, "y1": 20.0},
                "abs": True,
                "file_name": "screen.png",
            },
            context("grounding_anything", (949, 1432)),
        )
    )
    assert results == []


def test_gta1_grounding():
    item = one(
        gta1_grounding,
        {
            "dataset": "omniact",
            "uuid": "0ce7f27b-0d76-4276-a624-39fc1836b46e",
            "image": {"bytes": png_bytes()},
            "bbox": [33, 75, 534, 132],
            "instruction": "Tap the Search Maps field.",
        },
        wh=(2880, 1800),
    )
    assert item["bbox_xyxy"] == [33.0, 75.0, 534.0, 132.0]
    assert item["instruction"] == "Tap the Search Maps field."


def test_gui_drag():
    item = one(
        gui_drag,
        {
            "images": ["screen.png"],
            "conversations": [
                {"from": "system", "value": "The screen's resolution is 1000x800."},
                {"from": "human", "value": "<image>\nSelect the text"},
                {
                    "from": "gpt",
                    "value": '<tool_call>{"arguments":{"action":"left_click","coordinate":[10,20]}}</tool_call>'
                    '<tool_call>{"arguments":{"action":"left_click_drag","coordinate":[30,40]}}</tool_call>',
                },
            ],
        },
    )
    assert item["drag_end"] == [30.0, 40.0]


def test_android_control():
    item = one(
        android_control,
        {
            "episode_id": 1,
            "screenshots": [png_bytes()],
            "screenshot_widths": [1000],
            "screenshot_heights": [800],
            "actions": ['{"action_type":"click","x":10,"y":20}'],
            "step_instructions": ["Click Save"],
        },
        source="android_control",
    )
    assert item["point"] == [10.0, 20.0]


def test_android_control_iter_records_reads_gcs_shard(tmp_path):
    import gzip
    import struct

    from tfrecord import example_pb2

    example = example_pb2.Example()
    features = example.features.feature
    features["episode_id"].int64_list.value.append(1)
    features["screenshots"].bytes_list.value.append(png_bytes())
    features["screenshot_widths"].int64_list.value.append(1000)
    features["screenshot_heights"].int64_list.value.append(800)
    features["actions"].bytes_list.value.append(b'{"action_type":"click","x":10,"y":20}')
    features["step_instructions"].bytes_list.value.append(b"Click Save")
    payload = example.SerializeToString()
    with gzip.open(tmp_path / "android_control-00000-of-00020", "wb") as handle:
        handle.write(struct.pack("<Q", len(payload)) + b"\x00" * 4 + payload + b"\x00" * 4)
    records = list(android_control.iter_records(tmp_path, Context("android_control", None, None)))
    assert len(records) == 1
    assert records[0]["point"] == [10.0, 20.0]
    assert records[0]["platform"] == "android"


def test_android_control_curated():
    item = one(
        android_control_curated,
        {
            "image": "screen.png",
            "instruction": "Click Save",
            "gt_action": "click",
            "gt_coordinate": [10, 20],
            "gt_max_bbox": [1, 2, 30, 40],
        },
    )
    assert item["bbox_xyxy"] == [1.0, 2.0, 30.0, 40.0]
    assert item["point"] is None


def test_android_control_curated_long_press_is_a_point():
    item = one(
        android_control_curated,
        {
            "image": "screen.png",
            "instruction": "Hold the icon",
            "gt_action": "long_press",
            "gt_coordinate": [200, 430],
            "gt_min_bbox": [53, 424, 399, 885],
            "gt_max_bbox": [53, 424, 399, 885],
        },
    )
    assert item["bbox_xyxy"] is None
    assert item["point"] == [200.0, 430.0]
    assert item["action"] == "long_press"


def test_os_genesis_mobile():
    item = one(
        os_genesis_mobile,
        {
            "id": "aw_stage1_task1_199",
            "image": "74054aa3-9bb6-41c2-a932-f195d0374648.png",
            "conversations": [
                {"from": "human", "value": "<image>\nYou are a GUI task expert..."},
                {
                    "from": "gpt",
                    "value": "Low-level thought: Click on the 'Stats' tab to view detailed statistics of the "
                    "activity.\naction: {\"action_type\":\"click\",\"x\":135.0,\"y\":191.0}",
                },
            ],
        },
        wh=(1080, 2400),
    )
    assert item["point"] == [135.0, 191.0]
    assert item["instruction"] == "Click on the 'Stats' tab to view detailed statistics of the activity."
    assert item["action"] == "click"
    assert item["platform"] == "android"


def test_os_genesis_mobile_skips_non_point_actions():
    for gpt in (
        'Low-level thought: Open the app.\naction: {"action_type":"open_app", "app_name":"Tasks"}',
        'Low-level thought: Scroll down.\naction: {"action_type":"scroll", "direction":"down"}',
        'action: {"action_type":"click","x":135.0,"y":191.0}',
    ):
        results = list(
            os_genesis_mobile.adapt(
                {
                    "id": "step",
                    "image": "screen.png",
                    "conversations": [{"from": "gpt", "value": gpt}],
                },
                context("os_genesis_mobile", (1080, 2400)),
            )
        )
        assert results == [], gpt


def test_rico_widget_yields_one_record_per_caption():
    results = list(
        rico_widget.adapt(
            {
                "screenId": 49526,
                "captions": ["get more information", "go to options"],
                "bbox": [0.8833333333333333, 0.04375, 0.9805555555555555, 0.0984375],
                "file_name": "rico/49526.jpg",
                "app_package_name": "com.traveloka.android",
                "image": {"bytes": png_bytes()},
            },
            context("rico_widget", (540, 960)),
        )
    )
    assert len(results) == 2
    assert results[0]["instruction"] == "get more information"
    assert results[1]["instruction"] == "go to options"
    assert results[0]["bbox_xyxy"] == [477.0, 42.0, 529.5, 94.5]
    assert results[0]["app"] == "com.traveloka.android"
    assert results[0]["platform"] == "android"


def test_rico_refexp():
    item = one(
        rico_refexp,
        {
            "image": {"bytes": png_bytes()},
            "image_id": "51807",
            "prompt": "click on the image beside the option traffic",
            "target_bounding_box": {"xmax": 1.0, "xmin": 0.8490740656852722, "ymax": 0.7208333611488342, "ymin": 0.6119791865348816},
        },
        wh=(1080, 1920),
    )
    assert item["bbox_xyxy"] == pytest.approx([917.0, 1175.0, 1080.0, 1384.0], abs=0.5)
    assert item["platform"] == "android"
    assert item["image_ref"].endswith("rico/51807.jpg")


def test_rico_refexp_skips_incomplete_box():
    results = list(
        rico_refexp.adapt(
            {"image_id": "1", "prompt": "click it", "target_bounding_box": {"xmin": 0.1}},
            context("rico_refexp", (1080, 1920)),
        )
    )
    assert results == []


def test_gui_odyssey():
    items = list(
        gui_odyssey.adapt(
            {
                "episode_id": "episode",
                "device_info": {"w": 1344, "h": 2992},
                "task_info": {"app": ["App"]},
                "steps": [
                    {
                        "step": 0,
                        "screenshot": "episode_0.png",
                        "action": "CLICK",
                        "info": [[848, 664], [848, 664]],
                        "sam2_bbox": [838, 642, 860, 670],
                        "low_level_instruction": "Open the app",
                    },
                    {
                        "step": 1,
                        "screenshot": "episode_1.png",
                        "action": "SCROLL",
                        "info": [[672, 2000], [672, 800]],
                        "sam2_bbox": [],
                        "low_level_instruction": "Scroll down",
                    },
                    {
                        "step": 2,
                        "screenshot": "episode_2.png",
                        "action": "CLICK",
                        "info": [[932, 72], [932, 72]],
                        "sam2_bbox": [],
                        "low_level_instruction": "Open search",
                    },
                    {
                        "step": 3,
                        "screenshot": "episode_3.png",
                        "action": "TEXT",
                        "info": "hello",
                        "sam2_bbox": [],
                        "low_level_instruction": "Type hello",
                    },
                ],
            },
            context("gui_odyssey"),
        )
    )
    # coordinates stay absolute screenshot pixels; they are not 0-1000 normalized
    assert [item["action"] for item in items] == ["click", "scroll", "click"]
    assert items[0]["point"] is None
    assert items[0]["bbox_xyxy"] == [838.0, 642.0, 860.0, 670.0]
    assert items[1]["drag_start"] == [672.0, 2000.0]
    assert items[1]["drag_end"] == [672.0, 800.0]
    assert items[2]["point"] == [932.0, 72.0]


def test_omniact(tmp_path):
    (tmp_path / "data/tasks/web/shop").mkdir(parents=True)
    (tmp_path / "data/tasks/web/shop/task_1.2.txt").write_text(
        "Task: Open the cart\nOutput Script:\npyautogui.click(1288.5,116.0)"
    )
    (tmp_path / "data/metadata/web/boxes/shop").mkdir(parents=True)
    (tmp_path / "data/metadata/web/boxes/shop/screen1_boxes.json").write_text(
        json.dumps(
            {
                "example_0": {"top_left": [1277, 106], "bottom_right": [1300, 126], "valid": 1, "label": "cart"},
                "example_1": {"top_left": [0, 0], "bottom_right": [1440, 900], "valid": 1, "label": "page"},
            }
        )
    )
    (tmp_path / "data/data/web/shop").mkdir(parents=True)
    Image.new("RGB", (1440, 900), "white").save(tmp_path / "data/data/web/shop/screen1.png")
    (tmp_path / "train.json").write_text(json.dumps({"0": {"task": "data/tasks/web/shop/task_1.2.txt"}}))
    ctx = Context("omniact", "owner/repo", "a" * 40, root=tmp_path)
    records = list(omniact.iter_records(tmp_path, ctx))
    assert len(records) == 1
    item = records[0]
    assert item["instruction"] == "Open the cart"
    # the smallest box containing the click point wins over the full-page box
    assert item["bbox_xyxy"] == [1277.0, 106.0, 1300.0, 126.0]
    assert item["image_wh"] == [1440, 900]
    assert item["platform"] == "web"
    assert item["app"] == "shop"


def test_hcompany_trajectories(tmp_path):
    image_dir = tmp_path / "img/trajectory"
    image_dir.mkdir(parents=True)
    Image.new("RGB", (1280, 720), "white").save(image_dir / "image.webp")
    ctx = Context("hcompany_trajectories", "owner/repo", "a" * 40, root=tmp_path)
    records = list(
        hcompany_trajectories.adapt(
            {
                "id": "trajectory",
                "benchmark": "OSWorld 2",
                "steps": [
                    {
                        "image": "img/trajectory/image.webp",
                        "calls": [{"name": "click_desktop", "args": {"element": "Save", "x": 250, "y": 500}}],
                    }
                ],
            },
            ctx,
        )
    )
    assert len(records) == 1
    assert records[0]["image_wh"] == [1280, 720]
    assert records[0]["point"] == [320.0, 360.0]
    assert records[0]["platform"] == "desktop"


def test_hcompany_trajectories_parses_dirty_coordinates():
    def call(x, y):
        return {"name": "click_desktop", "args": {"element": "Save", "x": x, "y": y}}

    def point(x, y):
        records = list(hcompany_trajectories.adapt({"id": "t", "benchmark": "OSWorld", "steps": [
            {"image": "img/t/image.webp", "calls": [call(x, y)]}
        ]}, context("hcompany_trajectories", (1000, 800))))
        return records[0]["point"] if records else None

    assert point(250, 500) == [250.0, 400.0]
    assert point(250.0, 499.5) == [250.0, 399.6]
    assert point("250\n</", " 500 ") == [250.0, 400.0]
    assert point("<tool_call>250", "500</tool_call>") == [250.0, 400.0]
    for x, y in (
        (None, 500),
        ("v2", 500),
        ("y=500", 500),
        ("(250, 500)", 500),
        ("٢٥٠", 500),
        (True, 500),
        (float("nan"), 500),
        (float("inf"), 500),
        ([601, 860], None),
    ):
        assert point(x, y) is None, (x, y)

    assert hcompany_trajectories.parse_point(None) is None
    assert hcompany_trajectories.parse_point({}) is None


def test_hcompany_trajectories_counts_dropped_points_once_per_run(tmp_path, capsys):
    steps = [
        {"image": "img/t/image.webp", "calls": [
            {"name": "mobile_click", "args": {"element": "Retro Music", "x": [601, 860]}},
            {"name": "click_desktop", "args": {"element": "Save", "x": 1, "y": 2}},
        ]},
        {"image": "img/t/image.webp", "calls": [{"name": "shell", "args": {"command": "ls", "x": "junk"}}]},
    ]
    (tmp_path / "data/t").mkdir(parents=True)
    (tmp_path / "data/t/a.json").write_text(json.dumps({"id": "a", "benchmark": "OSWorld", "steps": steps}))
    (tmp_path / "data/t/b.json").write_text(json.dumps({"id": "b", "benchmark": "PinchBench", "steps": steps}))
    ctx = Context("hcompany_trajectories", "owner/repo", "a" * 40, root=tmp_path, image_wh=(1000, 1000))
    records = list(hcompany_trajectories.iter_records(tmp_path, ctx))
    assert len(records) == 1
    assert records[0]["point"] == [1.0, 2.0]
    assert capsys.readouterr().out.splitlines() == [
        "hcompany_trajectories: dropped 1 point calls with an unparsable coordinate"
    ]


def test_hcompany_trajectories_mobile_click():
    item = one(
        hcompany_trajectories,
        {
            "id": "trajectory",
            "benchmark": "AndroidWorld",
            "steps": [
                {
                    "image": "img/trajectory/image.webp",
                    "calls": [{"name": "mobile_click", "args": {"element": "REC", "x": 500, "y": 495}}],
                }
            ],
        },
        wh=(1440, 3120),
    )
    assert item["point"] == [720.0, 1544.4]
    assert item["platform"] == "android"
    assert item["action"] == "click"


def test_hcompany_trajectories_drops_non_gui_benchmarks():
    for benchmark in ("AutomationBench", "PinchBench", "Agents' Last Exam"):
        records = list(
            hcompany_trajectories.adapt(
                {
                    "id": "trajectory",
                    "benchmark": benchmark,
                    "steps": [
                        {
                            "image": "img/trajectory/image.webp",
                            "calls": [{"name": "click_desktop", "args": {"element": "Save", "x": 250, "y": 500}}],
                        }
                    ],
                },
                context("hcompany_trajectories", (1280, 720)),
            )
        )
        assert records == [], benchmark

