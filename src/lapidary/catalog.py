"""Scholarly script catalog: real phrases, transliteration, and glosses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    id: str
    script: str
    title: str
    text: str
    transliteration: str
    gloss_en: str
    gloss_ja: str
    source: str
    layout: str = "lines"
    direction: str = ""
    technique: str = "auto"
    surface: str = "auto"
    notes: str = ""


@dataclass(frozen=True)
class ScriptInfo:
    id: str
    name: str
    name_ja: str
    kind: str
    unicode_block: str
    default_technique: str
    default_surface: str
    font_key: str
    description: str
    iso15924: str = ""
    default_direction: str = "ltr"


SCRIPTS: dict[str, ScriptInfo] = {
    "egyptian": ScriptInfo(
        id="egyptian",
        name="Egyptian Hieroglyphs",
        name_ja="エジプト聖刻文字",
        kind="deciphered",
        unicode_block="U+13000..U+1342F",
        default_technique="carve",
        default_surface="sandstone",
        font_key="egyptian",
        description="Gardiner-based hieroglyphs with royal and offering formulae.",
        iso15924="Egyp",
        default_direction="rtl",
    ),
    "cuneiform": ScriptInfo(
        id="cuneiform",
        name="Sumero-Akkadian Cuneiform",
        name_ja="シュメール・アッカド楔形文字",
        kind="deciphered",
        unicode_block="U+12000..U+123FF",
        default_technique="impress",
        default_surface="clay",
        font_key="cuneiform",
        description="Wedge signs impressed with a reed stylus into clay.",
        iso15924="Xsux",
    ),
    "runic": ScriptInfo(
        id="runic",
        name="Elder Futhark",
        name_ja="古フサルク（ルーン文字）",
        kind="deciphered",
        unicode_block="U+16A0..U+16FF",
        default_technique="carve",
        default_surface="granite",
        font_key="runic",
        description="Angular carved runes of the older futhark.",
        iso15924="Runr",
    ),
    "greek": ScriptInfo(
        id="greek",
        name="Ancient Greek (polytonic / epigraphic)",
        name_ja="古代ギリシア語（ポリトニック／碑文体）",
        kind="deciphered",
        unicode_block="Greek and Coptic, polytonic",
        default_technique="carve",
        default_surface="marble",
        font_key="serif",
        description="Epigraphic capitals and polytonic literary Greek.",
        iso15924="Grek",
    ),
    "latin": ScriptInfo(
        id="latin",
        name="Classical Roman lapidary capitals",
        name_ja="古典ローマ碑文大文字",
        kind="deciphered",
        unicode_block="Basic Latin",
        default_technique="carve",
        default_surface="marble",
        font_key="serif",
        description="V-cut Roman square capitals with interpuncts.",
        iso15924="Latn",
    ),
    "phoenician": ScriptInfo(
        id="phoenician",
        name="Phoenician",
        name_ja="フェニキア文字",
        kind="deciphered",
        unicode_block="U+10900..U+1091F",
        default_technique="carve",
        default_surface="limestone",
        font_key="phoenician",
        description="Right-to-left Phoenician abjad of royal inscriptions.",
        iso15924="Phnx",
        default_direction="rtl",
    ),
    "aramaic": ScriptInfo(
        id="aramaic",
        name="Imperial Aramaic",
        name_ja="帝国アラム文字",
        kind="deciphered",
        unicode_block="U+10840..U+1085F",
        default_technique="ink",
        default_surface="papyrus",
        font_key="aramaic",
        description="Imperial Aramaic used across the Achaemenid chancery.",
        iso15924="Armi",
        default_direction="rtl",
    ),
    "linear_a": ScriptInfo(
        id="linear_a",
        name="Linear A",
        name_ja="線文字A",
        kind="undeciphered",
        unicode_block="U+10600..U+10767",
        default_technique="impress",
        default_surface="minoan_clay",
        font_key="linear_a",
        description="Minoan accounting and libation signs; language undeciphered.",
        iso15924="Lina",
    ),
    "phaistos": ScriptInfo(
        id="phaistos",
        name="Phaistos Disc",
        name_ja="ファイストスの円盤",
        kind="undeciphered",
        unicode_block="U+101D0..U+101FF",
        default_technique="stamp",
        default_surface="terracotta",
        font_key="phaistos",
        description="Stamped clay signs of the Phaistos Disc, still undeciphered.",
        iso15924="Zzzz",
    ),
    "old_persian": ScriptInfo(
        id="old_persian",
        name="Old Persian cuneiform",
        name_ja="古代ペルシア楔形文字",
        kind="deciphered",
        unicode_block="U+103A0..U+103DF",
        default_technique="carve",
        default_surface="limestone",
        font_key="old_persian",
        description="Achaemenid Old Persian, written left to right with the word divider.",
        iso15924="Xpeo",
    ),
    "linear_b": ScriptInfo(
        id="linear_b",
        name="Linear B",
        name_ja="線文字B",
        kind="deciphered",
        unicode_block="U+10000..U+1007F",
        default_technique="impress",
        default_surface="clay",
        font_key="linear_b",
        description="Mycenaean Greek syllabary of palace archives.",
        iso15924="Linb",
    ),
    "brahmi": ScriptInfo(
        id="brahmi",
        name="Brahmi",
        name_ja="ブラーフミー文字",
        kind="deciphered",
        unicode_block="U+11000..U+1107F",
        default_technique="carve",
        default_surface="sandstone",
        font_key="brahmi",
        description="Ashokan Brahmi of the early Indian edicts.",
        iso15924="Brah",
    ),
    "cypriot": ScriptInfo(
        id="cypriot",
        name="Cypriot syllabary",
        name_ja="キュプロス音節文字",
        kind="deciphered",
        unicode_block="U+10800..U+1083F",
        default_technique="carve",
        default_surface="limestone",
        font_key="cypriot",
        description="Arcado-Cypriot syllabic Greek, descendant of Cypro-Minoan.",
        iso15924="Cprt",
        default_direction="rtl",
    ),
    "rongorongo": ScriptInfo(
        id="rongorongo",
        name="Rongorongo (original vector signs)",
        name_ja="ロンゴロンゴ（独自ベクトル字形）",
        kind="undeciphered",
        unicode_block="unencoded; original SVG sign set",
        default_technique="carve",
        default_surface="wood",
        font_key="svg",
        description="Undeciphered Easter Island script drawn as original vector signs.",
        iso15924="Zzzz",
    ),
    "indus": ScriptInfo(
        id="indus",
        name="Indus-style signs (original vector signs)",
        name_ja="インダス風字形（独自ベクトル字形）",
        kind="undeciphered",
        unicode_block="unencoded; original SVG sign set",
        default_technique="stamp",
        default_surface="steatite",
        font_key="svg",
        description="Undeciphered Indus seal signs drawn as original vector signs.",
        iso15924="Zzzz",
    ),
    "ugaritic": ScriptInfo(
        id="ugaritic",
        name="Ugaritic",
        name_ja="ウガリット文字",
        kind="deciphered",
        unicode_block="U+10380..U+1039F",
        default_technique="impress",
        default_surface="clay",
        font_key="ugaritic",
        description="Alphabetic cuneiform of Late Bronze Age Ugarit, written left to right.",
        iso15924="Ugar",
    ),
    "ogham": ScriptInfo(
        id="ogham",
        name="Ogham",
        name_ja="オガム文字",
        kind="deciphered",
        unicode_block="U+1680..U+169F",
        default_technique="carve",
        default_surface="granite",
        font_key="ogham",
        description="Irish standing-stone alphabet, traditionally read upward along the edge.",
        iso15924="Ogam",
        default_direction="vertical",
    ),
    "old_italic": ScriptInfo(
        id="old_italic",
        name="Old Italic / Etruscan",
        name_ja="古イタリア文字／エトルリア文字",
        kind="deciphered",
        unicode_block="U+10300..U+1032F",
        default_technique="carve",
        default_surface="limestone",
        font_key="old_italic",
        description="Etruscan and related Old Italic alphabets, usually written right to left.",
        iso15924="Ital",
        default_direction="rtl",
    ),
    "gothic": ScriptInfo(
        id="gothic",
        name="Gothic",
        name_ja="ゴート文字",
        kind="deciphered",
        unicode_block="U+10330..U+1034F",
        default_technique="ink",
        default_surface="parchment",
        font_key="gothic",
        description="Wulfila's Gothic alphabet, used for the Gothic Bible.",
        iso15924="Goth",
    ),
    "coptic": ScriptInfo(
        id="coptic",
        name="Coptic",
        name_ja="コプト文字",
        kind="deciphered",
        unicode_block="U+2C80..U+2CFF",
        default_technique="ink",
        default_surface="papyrus",
        font_key="coptic",
        description="Egyptian Christian script derived from Greek uncials and Demotic signs.",
        iso15924="Copt",
    ),
    "old_turkic": ScriptInfo(
        id="old_turkic",
        name="Old Turkic (Orkhon)",
        name_ja="突厥文字（オルホン）",
        kind="deciphered",
        unicode_block="U+10C00..U+10C4F",
        default_technique="carve",
        default_surface="granite",
        font_key="old_turkic",
        description="Orkhon runiform script of the Turkic khaganates, written right to left.",
        iso15924="Orkh",
        default_direction="rtl",
    ),
    "anatolian": ScriptInfo(
        id="anatolian",
        name="Anatolian Hieroglyphs",
        name_ja="アナトリア象形文字",
        kind="deciphered",
        unicode_block="U+14400..U+1467F",
        default_technique="carve",
        default_surface="basalt",
        font_key="anatolian",
        description="Hieroglyphic Luwian, often carved in boustrophedon on stone monuments.",
        iso15924="Hluw",
        default_direction="boustrophedon",
    ),
}


PRESETS: dict[str, Preset] = {
    "ankh-wedja-seneb": Preset(
        id="ankh-wedja-seneb",
        script="egyptian",
        title="Ankh wedja seneb",
        text="𓋹𓍑𓋴",
        transliteration="ꜥnḫ wḏꜣ snb",
        gloss_en="Life, prosperity, health.",
        gloss_ja="生命・繁栄・健康。",
        source="Standard Egyptian blessing written after royal names (Gardiner S34, U28, S29).",
        technique="carve",
        surface="sandstone",
    ),
    "nefer-maat": Preset(
        id="nefer-maat",
        script="egyptian",
        title="Nefer and Maat",
        text="𓄤\n𓌷𓏏𓁦",
        transliteration="nfr / mꜣꜥt",
        gloss_en="Good, beautiful; truth, justice, and cosmic order.",
        gloss_ja="善きもの・美しきもの。真理・正義・宇宙秩序。",
        source="Common Middle Egyptian lexemes: nfr (F35) and mꜣꜥt with the goddess classifier.",
        technique="carve",
        surface="sandstone",
    ),
    "nebmaatre": Preset(
        id="nebmaatre",
        script="egyptian",
        title="Nebmaatre in a cartouche",
        text="𓍹𓇳𓎟𓁦𓍺\n𓋹𓍑𓋴",
        transliteration="nb-mꜣꜥt-rꜥ / ꜥnḫ wḏꜣ snb",
        gloss_en="Nebmaatre, prenomen of Amenhotep III: Re is lord of Maat. Life, prosperity, health.",
        gloss_ja="アメンホテプ3世の即位名ネブマーアトラー。「ラーはマアトの主」。生命・繁栄・健康。",
        source="Royal prenomen written with honorific transposition, enclosed in a cartouche.",
        technique="carve",
        surface="sandstone",
        notes="Cartouche signs U+13379 and U+1337A frame the royal name.",
    ),
    "hotep-di-nisut": Preset(
        id="hotep-di-nisut",
        script="egyptian",
        title="Offering formula",
        text="𓇓𓏏𓊵𓏙",
        transliteration="ḥtp-ḏỉ-nsw",
        gloss_en="An offering which the king gives.",
        gloss_ja="王が与える供物。",
        source="Opening of the standard Egyptian offering formula.",
        technique="carve",
        surface="limestone",
    ),
    "shulgi-bagara": Preset(
        id="shulgi-bagara",
        script="cuneiform",
        title="Šulgi brick for Ningirsu",
        text=(
            "𒀭𒊩𒌆𒄈𒋢\n"
            "𒌨𒊕 𒆗𒂵\n"
            "𒀭𒂗𒆤𒆷\n"
            "𒈗𒀀𒉌\n"
            "𒀭𒂄𒄀\n"
            "𒍑 𒆗𒂵\n"
            "𒈗 𒋀𒀊𒆠𒈠\n"
            "𒈗 𒆠𒂗𒄀 𒆠𒌵𒆤\n"
            "𒂍 𒁀𒂵𒊏𒅗𒉌\n"
            "𒈬𒈾𒆕"
        ),
        transliteration=(
            "{d}nin-gir2-su / ur-sag kal-ga / {d}en-lil2-la2 / lugal-a-ni / "
            "{d}szul-gi / nita kal-ga / lugal uri5{ki}-ma / lugal ki-en-gi ki-uri-ke4 / "
            "e2 ba-gara2-ka-ni / mu-na-du3"
        ),
        gloss_en=(
            "For Ningirsu, mighty warrior of Enlil, his master, Šulgi, mighty man, "
            "king of Ur, king of Sumer and Akkad, built his Bagara temple."
        ),
        gloss_ja=(
            "エンリルの勇ましき戦士、主なるニンギルスのために、ウルの王、シュメールとアッカドの王、"
            "力強き男シュルギが、バガラ神殿を建てた。"
        ),
        source="RIME 3/2.01.02.15, stamped brick of Šulgi from Girsu (Ur III).",
        technique="impress",
        surface="clay",
    ),
    "lugal-dingir": Preset(
        id="lugal-dingir",
        script="cuneiform",
        title="King and god",
        text="𒀭𒈗\n𒂍𒃲",
        transliteration="dingir lugal / e2 gal",
        gloss_en="Divine king; great house (palace or temple).",
        gloss_ja="神なる王。大いなる家（宮殿・神殿）。",
        source="Core Sumerian logograms AN/DINGIR, LUGAL, E2, GAL.",
        technique="impress",
        surface="clay",
    ),
    "ek-erilaz": Preset(
        id="ek-erilaz",
        script="runic",
        title="Ek erilaz",
        text="ᛖᚲ ᛖᚱᛁᛚᚨᛉ",
        transliteration="ek erilaz",
        gloss_en="I, the erilaz (a runemaster or cultic title).",
        gloss_ja="我はエリラズ（ルーンの使い手・祭祀称号）。",
        source="Formula attested on the Lindholm amulet and related Migration Period objects.",
        technique="carve",
        surface="granite",
    ),
    "futhark": Preset(
        id="futhark",
        script="runic",
        title="Elder Futhark row",
        text="ᚠᚢᚦᚨᚱᚲᚷᚹ\nᚺᚾᛁᛃᛇᛈᛉᛊ\nᛏᛒᛖᛗᛚᛜᛞᛟ",
        transliteration="f u þ a r k g w / h n i j ï p z s / t b e m l ŋ d o",
        gloss_en="The twenty-four signs of the Elder Futhark, in the traditional three ættir.",
        gloss_ja="古フサルク二十四文字。伝統的な三つのアットに分ける。",
        source="Standard Elder Futhark inventory, as on the Kylver stone and related monuments.",
        technique="carve",
        surface="granite",
    ),
    "gnothi-seauton": Preset(
        id="gnothi-seauton",
        script="greek",
        title="Know thyself",
        text="ΓΝΩΘΙ ΣΕΑΥΤΟΝ\nγνῶθι σεαυτόν",
        transliteration="gnōthi seauton",
        gloss_en="Know thyself. Delphic maxim in epigraphic capitals and polytonic Greek.",
        gloss_ja="汝自身を知れ。デルフォイの箴言。碑文体大文字とポリトニック表記。",
        source="Delphic maxim recorded by Pausanias and later paroemiographers.",
        technique="carve",
        surface="marble",
    ),
    "spqr": Preset(
        id="spqr",
        script="latin",
        title="Senatus Populusque Romanus",
        text="SENATVS\nPOPVLVSQVE\nROMANVS\nSPQR",
        transliteration="Senatus Populusque Romanus",
        gloss_en="The Senate and People of Rome.",
        gloss_ja="ローマの元老院と人民。",
        source="Standard Roman public formula, carved in lapidary capitals with V for U.",
        technique="carve",
        surface="marble",
    ),
    "ahiram": Preset(
        id="ahiram",
        script="phoenician",
        title="Ahiram sarcophagus opening",
        text="𐤀𐤓𐤍 𐤆 𐤐𐤏𐤋\n𐤀𐤕𐤁𐤏𐤋 𐤁𐤍 𐤀𐤇𐤓𐤌\n𐤌𐤋𐤊 𐤂𐤁𐤋",
        transliteration="ʾrn z pʿl / ʾtbʿl bn ʾḥrm / mlk gbl",
        gloss_en="This coffin Ittobaal made, son of Ahiram, king of Byblos.",
        gloss_ja="この棺は、ビブロス王アヒラムの子イトバアルが作った。",
        source=(
            "KAI 1, Ahiram sarcophagus, Byblos, c. 1000 BCE. "
            "Reading of the damaged name follows the common restoration."
        ),
        direction="rtl",
        technique="carve",
        surface="limestone",
    ),
    "tabnit": Preset(
        id="tabnit",
        script="phoenician",
        title="Tabnit of Sidon",
        text="𐤀𐤍𐤊 𐤕𐤁𐤍𐤕\n𐤊𐤄𐤍 𐤏𐤔𐤕𐤓𐤕\n𐤌𐤋𐤊 𐤑𐤃𐤍𐤌",
        transliteration="ʾnk tbnt / khn ʿštrt / mlk ṣdnm",
        gloss_en="I, Tabnit, priest of Astarte, king of the Sidonians.",
        gloss_ja="我はタブニト、アスタルテの祭司、シドン人の王。",
        source="Opening of the Tabnit sarcophagus inscription, Sidon, 5th century BCE.",
        direction="rtl",
        technique="carve",
        surface="limestone",
    ),
    "aramaic-peace": Preset(
        id="aramaic-peace",
        script="aramaic",
        title="Peace formula",
        text="𐡔𐡋𐡌\n𐡌𐡋𐡊𐡀",
        transliteration="šlm / mlkʾ",
        gloss_en="Peace. The king.",
        gloss_ja="平安。王。",
        source="Imperial Aramaic lexical forms šlm 'peace, well-being' and mlkʾ 'the king'.",
        direction="rtl",
        technique="ink",
        surface="papyrus",
    ),
    "ht13": Preset(
        id="ht13",
        script="linear_a",
        title="Hagia Triada tablet HT 13",
        text=(
            "𐘾 𐘉 𐘦 𐘳\n"
            "𐙍 𐄁 𐘃 𐄁\n"
            "𐘙 𐘍 𐄋 𐝆\n"
            "𐘃 𐘹 𐄔 𐄌\n"
            "𐘃 𐘸 𐄑 𐄍 𐝆\n"
            "𐙂 𐙀 𐘝 𐄐 𐄎\n"
            "𐘀 𐘤 𐙈 𐄐 𐄏\n"
            "𐘚 𐘬 𐘗 𐘤 𐄋\n"
            "𐙂 𐘁 𐄙 𐄒 𐝆"
        ),
        transliteration=(
            "KA-U-DE-TA / VIN TE / RE-ZA 5 J / TE-TU 56 / TE-KI 27 J / "
            "KU-ZU-NI 18 / DA-SI-*118 19 / I-DU-NE-SI 5 / KU-RO 130 J"
        ),
        gloss_en=(
            "Undeciphered Minoan accounting tablet. KU-RO is widely read as 'total'. "
            "The listed quantities close with 130 and the half-unit fraction J."
        ),
        gloss_ja=(
            "未解読のミノア会計粘土板。KU-RO は「合計」と広く読まれる。"
            "数量の末尾は 130 と半分を示す分数記号 J。"
        ),
        source="HT 13, Hagia Triada, LM IB, GORILA I. Numerals use Aegean Number signs.",
        technique="impress",
        surface="minoan_clay",
        notes="The language of Linear A remains undeciphered; only administrative conventions are glossed.",
    ),
    "ku-ro": Preset(
        id="ku-ro",
        script="linear_a",
        title="KU-RO total",
        text="𐙂𐘁\n𐄙𐄒𐝆",
        transliteration="KU-RO 130 J",
        gloss_en="KU-RO, 'total', followed by 130 and the half fraction, as on HT 13.",
        gloss_ja="KU-RO（合計）と、HT 13 と同じ 130 および半分の分数。",
        source="Closing line of HT 13.",
        technique="impress",
        surface="minoan_clay",
    ),
    "phaistos-side-a": Preset(
        id="phaistos-side-a",
        script="phaistos",
        title="Phaistos Disc, Side A opening",
        text=(
            "𐇑𐇛𐇜𐇐𐇡𐇽 𐇧𐇷𐇛 𐇬𐇼𐇖𐇽 𐇬𐇬𐇱 𐇑𐇛𐇓𐇷𐇰 𐇪𐇼𐇖𐇛 𐇪𐇻𐇗 "
            "𐇑𐇛𐇕𐇡 𐇮𐇩𐇲 𐇑𐇛𐇸𐇢𐇲 𐇐𐇸𐇷𐇖 𐇑𐇛𐇯𐇦𐇵𐇽 𐇶𐇚 𐇑𐇪𐇨𐇙𐇦𐇡 "
            "𐇫𐇐𐇽 𐇑𐇛𐇮𐇩𐇽 𐇑𐇛𐇪𐇪𐇲𐇴𐇤 𐇰𐇦 𐇑𐇛𐇮𐇩𐇽 𐇑𐇪𐇨𐇙𐇦𐇡 "
            "𐇫𐇐𐇽 𐇑𐇛𐇮𐇩𐇽 𐇑𐇛𐇪𐇝𐇯𐇡𐇪 𐇕𐇡𐇠𐇢 𐇮𐇩𐇛 𐇑𐇛𐇜𐇐 "
            "𐇦𐇢𐇲𐇽 𐇙𐇒𐇵 𐇑𐇛𐇪𐇪𐇲𐇴𐇤 𐇜𐇐 𐇙𐇒𐇵"
        ),
        transliteration="Side A groups in Godart numbering, from the plumed-head opening to the closing arrow groups.",
        gloss_en="Undeciphered stamped groups from Side A of the Phaistos Disc, Godart numbering.",
        gloss_ja="ファイストスの円盤A面の押印群。ゴダール番号。言語は未解読。",
        source="Phaistos Disc Side A, Evans/Godart sign sequence, Unicode Phaistos Disc block.",
        layout="spiral",
        direction="rtl",
        technique="stamp",
        surface="terracotta",
    ),
    "pasileuse": Preset(
        id="pasileuse",
        script="cypriot",
        title="Pa-si-le-u-se",
        text="𐠞𐠪𐠐𐠄𐠩",
        transliteration="pa-si-le-u-se",
        gloss_en="King (Greek basileus), written in the Cypriot syllabary.",
        gloss_ja="王（ギリシア語 basileus）。キュプロス音節文字。",
        source="Standard Cypriot spelling of βασιλεύς, as on royal inscriptions of Cyprus.",
        direction="rtl",
        technique="carve",
        surface="limestone",
    ),
    "rongorongo-tablet": Preset(
        id="rongorongo-tablet",
        script="rongorongo",
        title="Rongorongo staff line",
        text="RR01 RR02 RR03 RR04 RR05 RR06 RR07 RR08",
        transliteration="undeciphered sign sequence",
        gloss_en="Undeciphered Rongorongo signs. No phonetic reading is claimed.",
        gloss_ja="未解読のロンゴロンゴ字形。音価の主張はしない。",
        source="Original vector drawings after published Rongorongo sign shapes; script remains undeciphered.",
        layout="reverse_boustrophedon",
        technique="carve",
        surface="wood",
    ),
    "indus-seal": Preset(
        id="indus-seal",
        script="indus",
        title="Indus-style seal line",
        text="IN01 IN02 IN03 IN04 IN05 IN06 IN07",
        transliteration="undeciphered sign sequence",
        gloss_en="Undeciphered Indus-style seal signs. No phonetic reading is claimed.",
        gloss_ja="未解読のインダス風印章字形。音価の主張はしない。",
        source="Original vector drawings after published Indus sign shapes; script remains undeciphered.",
        direction="rtl",
        technique="stamp",
        surface="steatite",
    ),
    "greek-ink": Preset(
        id="greek-ink",
        script="greek",
        title="Polytonic notebook line",
        text="γνῶθι σεαυτόν\nμηδὲν ἄγαν",
        transliteration="gnōthi seauton / mēden agan",
        gloss_en="Know thyself; nothing in excess.",
        gloss_ja="汝自身を知れ。何事も過ぎるなかれ。",
        source="Two Delphic maxims in polytonic Greek.",
        technique="ink",
        surface="parchment",
    ),
    "darius-king": Preset(
        id="darius-king",
        script="old_persian",
        title="I am Darius the king",
        text="𐎠𐎭𐎶 𐏐 𐎭𐎠𐎼𐎹𐎺𐎢𐏁 𐏐 𐎧𐏁𐎠𐎹𐎰𐎡𐎹",
        transliteration="adam Dārayavauš xšāyaθiya",
        gloss_en="I am Darius, the king.",
        gloss_ja="我はダレイオス、王である。",
        source="Opening formula of Darius I, as on the Behistun inscription and related Achaemenid texts.",
        technique="carve",
        surface="limestone",
    ),
    "potnia-athana": Preset(
        id="potnia-athana",
        script="linear_b",
        title="Athana Potnia",
        text="𐀀𐀲𐀙 𐀡𐀴𐀛𐀊",
        transliteration="a-ta-na po-ti-ni-ja",
        gloss_en="Athana, the Mistress (Potnia).",
        gloss_ja="アタナ、女神ポトニア。",
        source="Mycenaean divine name attested in the Linear B archives, including Knossos.",
        technique="impress",
        surface="clay",
    ),
    "devanampiya": Preset(
        id="devanampiya",
        script="brahmi",
        title="Devanampiya Piyadasi",
        text="𑀤𑁂𑀯𑀸𑀦𑀁𑀧𑀺𑀬\n𑀧𑀺𑀬𑀤𑀲𑀺",
        transliteration="devānaṃpiya piyadasi",
        gloss_en="Beloved of the Gods, Piyadasi: the royal style of Ashoka.",
        gloss_ja="神々に愛されし者ピヤダシ。アショーカ王の称号。",
        source="Royal style used in the Brahmi edicts of Ashoka.",
        technique="carve",
        surface="sandstone",
    ),
    "latin-ink": Preset(
        id="latin-ink",
        script="latin",
        title="Sit tibi terra levis",
        text="SIT TIBI TERRA LEVIS",
        transliteration="sit tibi terra levis",
        gloss_en="May the earth be light upon you.",
        gloss_ja="汝の上の土が軽からんことを。",
        source="Common Roman funerary wish, here written in ink on a notebook page.",
        technique="ink",
        surface="notebook",
    ),
    "baal-ugart": Preset(
        id="baal-ugart",
        script="ugaritic",
        title="King Baal of Ugarit",
        text="𐎎𐎍𐎋 𐎁𐎓𐎍",
        transliteration="mlk bʿl",
        gloss_en="King Baal.",
        gloss_ja="王バアル。",
        source="Ugaritic royal and mythological title mlk bʿl, written in the alphabetic cuneiform of Ugarit.",
        technique="impress",
        surface="clay",
    ),
    "maqqi-mucoi": Preset(
        id="maqqi-mucoi",
        script="ogham",
        title="Maqqi mucoi",
        text="᚛ᚋᚐᚊᚔᚋᚒᚉᚑᚔ᚜",
        transliteration="maqqi mucoi",
        gloss_en="Son of the kin-group: a standard Primitive Irish Ogham filiation formula.",
        gloss_ja="親族集団の子。原始アイルランド語オガムの系譜定型句。",
        source="Common formula on Irish Ogham standing stones, here with opening and closing feather marks.",
        direction="vertical",
        technique="carve",
        surface="granite",
    ),
    "mi-larthias": Preset(
        id="mi-larthias",
        script="old_italic",
        title="Mi Larthias",
        text="𐌌𐌉𐌋𐌀𐌓𐌈𐌉𐌀𐌔",
        transliteration="mi larθias",
        gloss_en="I am of Larthia: an Etruscan ownership formula.",
        gloss_ja="我はラルティアの所有物。エトルリア語の所有定型句。",
        source="Etruscan proprietary formula mi + personal name in the genitive, written right to left.",
        direction="rtl",
        technique="carve",
        surface="limestone",
    ),
    "atta-unsar": Preset(
        id="atta-unsar",
        script="gothic",
        title="Atta unsar",
        text="𐌰𐍄𐍄𐌰 𐌿𐌽𐍃𐌰𐍂",
        transliteration="atta unsar",
        gloss_en="Our Father: the opening of the Gothic Lord's Prayer.",
        gloss_ja="我らの父。ゴート語主の祈りの冒頭。",
        source="Wulfila, Gothic Bible, Matthew 6:9.",
        technique="ink",
        surface="parchment",
    ),
    "penjoeis": Preset(
        id="penjoeis",
        script="coptic",
        title="Our Lord Jesus Christ",
        text="ⲡⲉⲛϫⲟⲉⲓⲥ\nⲓⲏⲥⲟⲩⲥ ⲡⲉⲭⲣⲓⲥⲧⲟⲥ",
        transliteration="penjoeis iēsous pekhristos",
        gloss_en="Our Lord Jesus Christ.",
        gloss_ja="我らの主イエス・キリスト。",
        source="Standard Sahidic Coptic divine title.",
        technique="ink",
        surface="papyrus",
    ),
    "turk-budun": Preset(
        id="turk-budun",
        script="old_turkic",
        title="Turk budun",
        text="𐱅𐰇𐰼𐰰𐰋𐰆𐰑𐰣",
        transliteration="türk budun",
        gloss_en="The Turkic people.",
        gloss_ja="突厥の民。",
        source="Opening ethnonym of the Orkhon inscriptions of the Second Turkic Khaganate.",
        direction="rtl",
        technique="carve",
        surface="granite",
    ),
    "bous-greek": Preset(
        id="bous-greek",
        script="greek",
        title="Archaic boustrophedon",
        text="ΑΘΕΝΑΙΟΙ\nΑΝΕΘΕΣΑΝ\nΤΟΙΔΙΙ",
        transliteration="Athēnaioi anethesan tōi Dii",
        gloss_en="The Athenians dedicated this to Zeus.",
        gloss_ja="アテナイ人らがこれをゼウスに奉献した。",
        source="Typical archaic Attic dedicatory formula, set here in boustrophedon lines.",
        direction="boustrophedon",
        technique="carve",
        surface="marble",
    ),
    "ego-mi": Preset(
        id="ego-mi",
        script="anatolian",
        title="I am",
        text="𔐀𔖻",
        transliteration="EGO-mi",
        gloss_en="I am: the Hieroglyphic Luwian first-person opening.",
        gloss_ja="我は。ヒエログリフ・ルウィ語の一人称導入。",
        source="Standard Hieroglyphic Luwian opening, Laroche signs 1 and 391.",
        direction="boustrophedon",
        technique="carve",
        surface="basalt",
    ),
}


DEFAULT_PRESET = {
    "egyptian": "nebmaatre",
    "cuneiform": "shulgi-bagara",
    "runic": "ek-erilaz",
    "greek": "gnothi-seauton",
    "latin": "spqr",
    "phoenician": "ahiram",
    "aramaic": "aramaic-peace",
    "linear_a": "ht13",
    "phaistos": "phaistos-side-a",
    "cypriot": "pasileuse",
    "old_persian": "darius-king",
    "linear_b": "potnia-athana",
    "brahmi": "devanampiya",
    "rongorongo": "rongorongo-tablet",
    "indus": "indus-seal",
    "ugaritic": "baal-ugart",
    "ogham": "maqqi-mucoi",
    "old_italic": "mi-larthias",
    "gothic": "atta-unsar",
    "coptic": "penjoeis",
    "old_turkic": "turk-budun",
    "anatolian": "ego-mi",
}


def list_scripts() -> list[ScriptInfo]:
    return list(SCRIPTS.values())


def list_presets(script: str | None = None) -> list[Preset]:
    presets = list(PRESETS.values())
    if script is None:
        return presets
    return [p for p in presets if p.script == script]


def get_script(script_id: str) -> ScriptInfo:
    try:
        return SCRIPTS[script_id]
    except KeyError as exc:
        known = ", ".join(SCRIPTS)
        raise KeyError(f"Unknown script {script_id!r}. Known: {known}") from exc


def get_preset(preset_id: str) -> Preset:
    try:
        return PRESETS[preset_id]
    except KeyError as exc:
        known = ", ".join(PRESETS)
        raise KeyError(f"Unknown preset {preset_id!r}. Known: {known}") from exc


def resolve_text(
    script: str,
    preset: str | None = None,
    text: str | None = None,
) -> tuple[ScriptInfo, Preset | None, str]:
    info = get_script(script)
    chosen: Preset | None = None
    if preset:
        chosen = get_preset(preset)
        if chosen.script != script:
            raise ValueError(f"Preset {preset!r} belongs to {chosen.script}, not {script}")
    elif text is None:
        chosen = get_preset(DEFAULT_PRESET[script])
    body = text if text is not None else (chosen.text if chosen else "")
    if not body.strip():
        raise ValueError("No inscription text provided")
    return info, chosen, body
