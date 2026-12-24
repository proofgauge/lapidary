from lapidary.catalog import PRESETS, SCRIPTS, list_presets, resolve_text
from lapidary.fonts import looks_like_tofu, missing_glyphs


def test_every_script_has_a_preset():
    scripts = {p.script for p in PRESETS.values()}
    assert scripts == set(SCRIPTS)


def test_presets_have_glosses():
    for preset in list_presets():
        assert preset.transliteration
        assert preset.gloss_en
        assert preset.gloss_ja
        assert preset.source


def test_unicode_presets_have_no_missing_or_tofu_glyphs():
    for preset in list_presets():
        if preset.script in {"rongorongo", "indus", "paleo-hebrew", "oracle-bone"}:
            continue
        missing = missing_glyphs(preset.text)
        assert missing == [], f"{preset.id} missing {missing}"
        tofu = [ch for ch in preset.text if looks_like_tofu(ch)]
        assert tofu == [], f"{preset.id} tofu {tofu}"


def test_resolve_default_text():
    info, preset, text = resolve_text("egyptian")
    assert info.id == "egyptian"
    assert preset is not None
    assert "𓋹" in text or "𓍹" in text
