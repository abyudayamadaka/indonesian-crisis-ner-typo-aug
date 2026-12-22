import os
import subprocess
import tempfile
import pandas as pd
import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

SRC_DOCX = "artifacts/file_generation/ttl=63d/output/Final_Project_SML_Kelompok_9_V3_IEEE.docx"
OUT_DOCX = "artifacts/file_generation/ttl=63d/output/Final_Project_SML_Kelompok_9_V4_IEEE.docx"
MID_DIR = "artifacts/file_generation/ttl=63d/intermediate"
FIG_DIR = "artifacts/file_generation/ttl=63d/output/figures_v4"

FIG1 = os.path.join(FIG_DIR, "fig1_pipeline_v4.png")
FIG2 = os.path.join(FIG_DIR, "fig2_diff_and_normfirst_v4.png")
FIG3 = os.path.join(FIG_DIR, "fig3_canine_and_poc_v4.png")

IEEE_BLUE = RGBColor(0x00, 0x62, 0x9B)
TEXT_DARK = RGBColor(0x1E, 0x1E, 0x1E)
COL_W = 3.25


def set_cell_shading(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:fill="{hex_color}"/>'))


def set_table_borders(table, color="B0C4DE"):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:color="D9E2EC"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    ))


def add_body_p(doc, text="", bold_prefix=None, space_after=4.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size_pt=9.5):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.07
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(size_pt)
        r0.font.bold = True
        r0.font.color.rgb = TEXT_DARK
    if text:
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size_pt)
        r.font.color.rgb = TEXT_DARK
    return p


def add_mono_block(doc, lines, title=None):
    if title:
        tp = doc.add_paragraph()
        tp.paragraph_format.space_before = Pt(4)
        tp.paragraph_format.space_after = Pt(1.5)
        tp.paragraph_format.keep_with_next = True
        rt = tp.add_run(title)
        rt.font.name = "Helvetica Neue"
        rt.font.size = Pt(8.0)
        rt.font.bold = True
        rt.font.color.rgb = IEEE_BLUE
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Inches(0.08)
    p.paragraph_format.line_spacing = 1.02
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:fill="F4F7FA"/>'))
    pPr.append(parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="12" w:space="4" w:color="00629B"/>'
        f'<w:top w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/>'
        f'</w:pBdr>'
    ))
    for i, line in enumerate(lines):
        r = p.add_run(line + ("\n" if i < len(lines) - 1 else ""))
        r.font.name = "Courier New"
        r.font.size = Pt(7.1)
        r.font.color.rgb = TEXT_DARK
    return p


def add_ieee_h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Helvetica Neue"
    r.font.size = Pt(9.2)
    r.font.bold = True
    r.font.color.rgb = IEEE_BLUE
    return p


def add_ieee_h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Helvetica Neue"
    r.font.size = Pt(8.8)
    r.font.bold = True
    r.font.italic = True
    r.font.color.rgb = TEXT_DARK
    return p


def add_bullet_p(doc, bold_prefix, text, size_pt=9.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.16)
    p.paragraph_format.first_line_indent = Inches(-0.12)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.05
    r_b = p.add_run(bold_prefix)
    r_b.font.name = "Times New Roman"
    r_b.font.size = Pt(size_pt)
    r_b.font.bold = True
    r_b.font.color.rgb = TEXT_DARK
    r_t = p.add_run(text)
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(size_pt)
    r_t.font.color.rgb = TEXT_DARK
    return p


def add_ieee_figure(doc, img_path, caption, width_in=3.26):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(img_path, width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(5)
    cp.paragraph_format.line_spacing = 1.02
    r = cp.add_run(caption)
    r.font.name = "Times New Roman"
    r.font.size = Pt(8.0)
    r.font.color.rgb = TEXT_DARK


def add_ieee_table(doc, title, headers, rows, col_widths, font_pt=7.1, target_w=COL_W):
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(5)
    tp.paragraph_format.space_after = Pt(1.5)
    tp.paragraph_format.keep_with_next = True
    rt = tp.add_run(title)
    rt.font.name = "Helvetica Neue"
    rt.font.size = Pt(7.8)
    rt.font.bold = True
    rt.font.color.rgb = IEEE_BLUE

    total_w = sum(col_widths)
    scaled_widths = [w * (target_w / total_w) for w in col_widths]

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    for old_tag in ("w:tblW", "w:tblLayout", "w:tblCellMar"):
        for el in tblPr.findall(qn(old_tag)):
            tblPr.remove(el)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(round(target_w * 1440))}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblPr.append(parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        f'<w:top w:w="26" w:type="dxa"/><w:bottom w:w="26" w:type="dxa"/>'
        f'<w:left w:w="28" w:type="dxa"/><w:right w:w="28" w:type="dxa"/>'
        f'</w:tblCellMar>'
    ))
    old_grid = tbl._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl._tbl.remove(old_grid)
    grid = OxmlElement("w:tblGrid")
    for sw in scaled_widths:
        grid.append(parse_xml(f'<w:gridCol {nsdecls("w")} w:w="{int(round(sw * 1440))}"/>'))
    tblPr.addnext(grid)
    set_table_borders(tbl)

    hdr_trPr = tbl.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(parse_xml(f"<w:tblHeader {nsdecls('w')}/>"))
    hdr_trPr.append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        tcPr = cell._tc.get_or_add_tcPr()
        for el in tcPr.findall(qn("w:tcW")):
            tcPr.remove(el)
        tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(scaled_widths[j] * 1440))}" w:type="dxa"/>'))
        set_cell_shading(cell, "00629B")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row in enumerate(rows):
        trPr = tbl.rows[i + 1]._tr.get_or_add_trPr()
        trPr.append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
        bg = "F4F7FA" if i % 2 == 1 else None
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            tcPr = cell._tc.get_or_add_tcPr()
            for el in tcPr.findall(qn("w:tcW")):
                tcPr.remove(el)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(scaled_widths[j] * 1440))}" w:type="dxa"/>'))
            if bg:
                set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1.3)
            p.paragraph_format.space_after = Pt(1.3)
            p.paragraph_format.line_spacing = 1.0
            is_bold = val.startswith("**") and val.endswith("**")
            clean_val = val[2:-2] if is_bold else val
            r = p.add_run(clean_val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_pt)
            r.font.bold = is_bold
            r.font.color.rgb = TEXT_DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)
    sp.add_run("").font.size = Pt(1.5)


def add_ref(doc, num, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.first_line_indent = Inches(-0.22)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.line_spacing = 1.01
    r = p.add_run(f"[{num}] {text}")
    r.font.name = "Times New Roman"
    r.font.size = Pt(7.9)
    r.font.color.rgb = TEXT_DARK


def compute_csv_stats():
    d = os.path.join(MID_DIR, "results_v3")
    def ms(df, col):
        return f"{df[col].mean():.2f}±{df[col].std(ddof=1):.2f}"
    out = {}
    for name, fn in [
        ("ib_tweet", "res_IndoBERTweet.csv"),
        ("ib_lem", "res_IndoLEM.csv"),
        ("ib_nlu", "indonlu_v3_results.csv"),
        ("canine", "res_CANINE.csv"),
    ]:
        df = pd.read_csv(os.path.join(d, fn))
        for cond in df["condition"].unique():
            sub = df[df["condition"] == cond]
            out[(name, cond)] = {
                "clean": ms(sub, "Clean_macro_f1"),
                "noisy": ms(sub, "Noisy400_macro_f1"),
                "nclean": ms(sub, "NoisyClean_macro_f1"),
            }
    sens_rows = []
    for label, fn in [
        ("r=0.30, k=2", "sens_rate0.30_k2.csv"),
        ("r=0.50, k=2", "sens_rate0.50_k2.csv"),
        ("r=0.70, k=1", "sens_rate0.70_k1.csv"),
        ("r=0.70, k=2 (default)", "sens_rate0.70_k2.csv"),
        ("r=0.70, k=3", "sens_rate0.70_k3.csv"),
        ("r=0.90, k=2", "sens_rate0.90_k2.csv"),
    ]:
        df = pd.read_csv(os.path.join(d, fn))
        sens_rows.append([label, ms(df, "Clean_macro_f1"), ms(df, "Noisy400_macro_f1"), ms(df, "NoisyClean_macro_f1")])
    out["sens"] = sens_rows

    eh = pd.read_csv(os.path.join(d, "event_held_out_results.csv"))
    eh_rows = []
    for cond, label in [("EventHeldOut_NoAug", "NoAug (Fire train)"), ("EventHeldOut_EntitySpecific_v3", "ES (k=2, Fire train)")]:
        sub = eh[eh["condition"] == cond]
        eh_rows.append([
            label,
            ms(sub, "NonFire_Clean_macro_f1"),
            ms(sub, "NonFire_GEM_macro_f1"),
            ms(sub, "NonFire_KEB_macro_f1"),
            ms(sub, "NonFire_KEC_macro_f1"),
        ])
    out["eh"] = eh_rows
    return out


def main():
    stats = compute_csv_stats()
    doc = Document(SRC_DOCX)

    # 1. Update Title (p[0]), Abstract (p[6]), Index Terms (p[7]) in Section 0
    p_title = doc.paragraphs[0]
    for r in p_title.runs:
        r.text = ""
    if p_title.runs:
        p_title.runs[0].text = "Why Entity-Specific Typo Augmentation Fails on Indonesian Crisis Tweets: Empirical Noise Mining and Controlled Evaluation for Named Entity Recognition"
    else:
        r = p_title.add_run("Why Entity-Specific Typo Augmentation Fails on Indonesian Crisis Tweets: Empirical Noise Mining and Controlled Evaluation for Named Entity Recognition")
        r.font.name = "Helvetica Neue"
        r.font.size = Pt(18)
        r.font.bold = True

    p_abs = doc.paragraphs[6]
    p_abs.text = ""
    ra0 = p_abs.add_run("ABSTRACT ")
    ra0.font.name = "Helvetica Neue"
    ra0.font.size = Pt(9.0)
    ra0.font.bold = True
    ra1 = p_abs.add_run(
        "Indonesian crisis tweets frequently contain character-level noise, including keyboard slips and colloquial shortenings, "
        "that degrade transformer-based Named Entity Recognition (NER) models trained on edited text. "
        "Although empirical error modeling offers a label-free alternative to handcrafted noise, unguarded fuzzy matching "
        "against raw tweet streams collides heavily with standard vocabulary. "
        "We construct a lexicon- and context-filtered mining pipeline over 269,213 unlabelled Indonesian crisis tweets and evaluate "
        "whether entity-conditioned typo augmentation improves robustness on a naturally noisy 400-tweet benchmark (Noisy_400). "
        "Two-annotator human validation on 210 mined pairs shows that consensus precision reaches 54.8% overall "
        "(38.3% pool-weighted), varying sharply by entity type (event 82.2%, organization 67.7%, location 34.0%). "
        "After removing false-positive collisions, error-type distributions no longer differ reliably across entity classes. "
        "Under step-matched five-seed fine-tuning of IndoBERT, entity-specific augmentation does not outperform unaugmented "
        "training on either clean or noisy evaluation sets, dropping macro-F1 on Noisy_400 from 55.92% to 54.22% and lowering "
        "clean-text performance by 1.40 points. "
        "Follow-up controls with stronger lexicon and edit-distance normalization, three-backbone replication, an 18-run learning-rate "
        "sweep on tokenization-free CANINE, and zero-shot GLiNER evaluation confirm this negative result. "
        "Error analysis shows that missed hashtags and contextual recall failures, rather than isolated character typos, "
        "dominate performance loss on crisis tweets."
    )
    ra1.font.name = "Times New Roman"
    ra1.font.size = Pt(9.0)

    p_idx = doc.paragraphs[7]
    p_idx.text = ""
    ri0 = p_idx.add_run("INDEX TERMS ")
    ri0.font.name = "Helvetica Neue"
    ri0.font.size = Pt(9.0)
    ri0.font.bold = True
    ri1 = p_idx.add_run(
        "Data augmentation, empirical error modeling, Indonesian crisis tweets, IndoBERT, CANINE, GLiNER, named entity recognition, negative results."
    )
    ri1.font.name = "Times New Roman"
    ri1.font.size = Pt(9.0)

    # 2. Remove all body elements after paragraph [7] (the Section 0 break) except final sectPr
    body_el = doc.element.body
    children = list(body_el)
    cut_idx = None
    for i, el in enumerate(children):
        if el.tag == qn("w:p"):
            pPr = el.find(qn("w:pPr"))
            if pPr is not None and pPr.find(qn("w:sectPr")) is not None:
                cut_idx = i
                break
    for el in children[cut_idx + 1:]:
        if el.tag != qn("w:sectPr"):
            body_el.remove(el)

    # ========================
    # I. INTRODUCTION
    # ========================
    add_ieee_h1(doc, "I. INTRODUCTION")
    add_body_p(
        doc,
        "During emergencies such as fires, floods, traffic accidents, and earthquakes, Indonesian citizens post "
        "real-time incident updates on Twitter/X containing key situational details: the crisis event (EVE), "
        "affected locations (LOC), and responding organizations (ORG). Extracting these spans reliably with "
        "Named Entity Recognition (NER) can support situational awareness and rapid response triage [1]–[4]. "
        "However, user-generated crisis posts exhibit informal orthography, abbreviations, and keyboard typos "
        "that create a sharp distribution shift from edited news corpora on which Indonesian transformer encoders "
        "are typically benchmarked [5]–[8]."
    )
    add_body_p(
        doc,
        "Character-level noise breaks subword tokenizers into fragmented pieces that shift contextual representations "
        "and degrade downstream sequence tasks [9]–[11]. To improve robustness without manual relabeling of noisy "
        "training corpora, researchers have explored both synthetic character corruption [12]–[15] and empirical "
        "error modeling mined from naturally occurring noisy text [16]. Prior empirical noise modeling assumes "
        "that mined error probabilities transfer directly to entity spans and improve target-domain F1 when injected "
        "during fine-tuning [16]. Yet Indonesian crisis tweets present two compounding risks for this assumption: "
        "first, noisy entity mentions are heavily outnumbered by standard colloquial words that collide under naive "
        "fuzzy matching; second, it remains untested whether entity-conditioned error distributions actually differ "
        "across crisis entity types once false collisions are removed, or whether step-matched subword and "
        "character-level encoders benefit from injecting them."
    )
    add_body_p(
        doc,
        "This study investigates three focused research questions:"
    )
    add_bullet_p(
        doc, "RQ1 (Noise Mining & Class Dependence): ",
        "How precisely does a lexicon- and context-filtered mining pipeline recover genuine entity typos from raw "
        "Indonesian crisis tweets, and do error-operation distributions still depend on entity class (EVE, LOC, ORG) "
        "after human validation removes false collisions?"
    )
    add_bullet_p(
        doc, "RQ2 (In-Domain Robustness): ",
        "Under step-matched training budgets, does entity-specific typo augmentation improve NER macro-F1 on a "
        "naturally noisy crisis-tweet test set compared with unaugmented baselines, stronger normalization-first "
        "pipelines, cross-architecture backbones (IndoBERTweet, IndoLEM, CANINE), and zero-shot GLiNER?"
    )
    add_bullet_p(
        doc, "RQ3 (Cross-Event Clean Transfer): ",
        "Separate from character-level noise, does entity-specific perturbation affect clean-text generalization "
        "when training strictly on fire incidents and evaluating on unseen crisis types (earthquake, fire, and traffic accidents)?"
    )
    add_body_p(
        doc,
        "Our work makes four contributions: (1) an auditable crisis-tweet noise mining and dual-annotator validation "
        "dataset with exact span-level agreement and pool-weighted precision estimates; (2) a statistical audit "
        "demonstrating that apparent class dependence in raw mined counts disappears on human-validated typos; "
        "(3) controlled step-matched, bootstrap, normalization-first, and CANINE learning-rate experiments establishing "
        "a consistent negative result against entity-specific typo augmentation; and (4) an error breakdown identifying "
        "hashtag segmentation and recall deficits, rather than character typos alone, as dominant bottlenecks."
    )

    # ========================
    # II. RELATED WORK
    # ========================
    add_ieee_h1(doc, "II. RELATED WORK")
    add_body_p(
        doc,
        "Indonesian crisis NLP has largely focused on tweet classification, spatial clustering, and disaster "
        "monitoring pipelines [1]–[4]. Ariyanto et al. [1] introduced an annotated Indonesian crisis-tweet dataset "
        "for semantic role labeling (SRL) covering four incident categories, providing the labeled foundation used "
        "here. Outside crisis domains, Indonesian NER benchmarks such as IndoNLU [6] and IndoLEM [7] established "
        "strong subword baselines, while IndoBERTweet [8] adapted vocabulary initialization to Indonesian Twitter. "
        "Subsequent Indonesian studies have explored compact span-based GLiNER [25], NusaBERT [24], medical news "
        "BiLSTM-CRF [23], political transcript NER [26], and waste-bank processing [27]. Across these efforts, "
        "performance on informal social media lags behind edited news because pretraining vocabulary and annotation "
        "guidelines rarely cover crisis-specific hashtags, abbreviations, and spelling drift."
    )
    add_body_p(
        doc,
        "Early robustness studies established that both synthetic and natural character noise severely impair neural "
        "sequence models [9]–[11]. Belinkov and Bisk [9] demonstrated that synthetic character perturbations fail to "
        "generalize cleanly to natural typos in machine translation, whereas Karpukhin et al. [10] showed that "
        "well-calibrated synthetic noise mixtures can recover part of that drop. On the defense side, Pruthi et al. [11] "
        "proposed word-recognition defenses against adversarial misspellings, while Salsabila et al. [12] released "
        "a widely used colloquial Indonesian normalization lexicon mapping informal forms to standard words. "
        "In sequence labeling specifically, Namysl et al. [13] introduced Noise-Aware Training (NAT) to regularize "
        "token representations, and later proposed empirical error modeling from OCR and typo corpora to match "
        "target noise distributions directly [14]. Synthetic NER augmentation surveys and method papers [15]–[19] "
        "similarly caution that naive entity replacement can distort label boundaries or overfit to artificial patterns "
        "unless carefully controlled."
    )
    add_body_p(
        doc,
        "Three architectural alternatives target robustness differently from data augmentation. First, tokenization-free "
        "encoders such as CANINE [20] operate directly on Unicode code points, eliminating fixed subword vocabularies. "
        "Second, generalist zero-shot span extractors such as GLiNER [21] match entity-type prompts directly against "
        "text spans rather than memorizing token-level BIO transitions. Third, preprocessing and normalization "
        "studies [22], [28] examine whether fixing spelling before inference outperforms training on corrupted text. "
        "Comparing these strategies against entity-conditioned empirical noise under a single step-matched protocol "
        "directly tests whether mining raw Indonesian crisis tweets yields practical NER gains."
    )
    add_body_p(
        doc,
        "Broader literature also situates our negative result within ongoing NER robustness challenges. "
        "Recent surveys of deep learning NER [29] and misspellings in NLP [30], alongside Indonesian colloquial "
        "and code-mixed benchmarks such as IndoCollex [31] and IndoRobusta [32], highlight how surface variation "
        "interacts with annotation quality. Data-quality and disaster-domain benchmarks including NERQual [33], "
        "IDRISI-RE [34], Indonesian NER reviews [35], social media feature fusion [36], adversarial entity "
        "evaluation (RockNER) [37], character-noisy continual pre-training [38], and Indonesian BiLSTM-CRF [39] "
        "similarly show that robustness rarely stems from isolated typo injection alone. Finally, emerging "
        "LLM-assisted rewriting and few-shot paradigms [40]–[44] offer complementary directions for handling "
        "rare entities and hashtags without hand-crafted character edits."
    )

    # ========================
    # III. METHODOLOGY
    # ========================
    add_ieee_h1(doc, "III. METHODOLOGY")
    add_ieee_figure(
        doc, FIG1,
        "Fig. 1. End-to-end experimental workflow spanning raw tweet deduplication, lexicon- and context-filtered error mining, "
        "dual-annotator consensus validation, validated P(o|c) estimation, entity-specific augmentation, step-matched training, "
        "and statistical evaluation (bootstrap, Holm-Bonferroni, and error breakdown).",
        width_in=3.26
    )

    add_ieee_h2(doc, "A. Corpus, SRL-to-NER Mapping, and Deduplication")
    add_body_p(
        doc,
        "We derive our labeled crisis-tweet splits from the Indonesian disaster SRL corpus of Ariyanto et al. [1], "
        "mapping semantic roles to three BIO-tagged NER entity types: event triggers (predicate/event spans) map to "
        "EVE; spatial/location arguments (ARG-LOC) map to LOC; and responding agencies or institutions (ARG-ORG / "
        "responder mentions) map to ORG, with all remaining tokens labeled O. The resulting splits contain 3,320 "
        "training tweets, 416 validation tweets, and 414 clean test tweets (test_clean). To evaluate robustness under "
        "real-world spelling drift without synthetic artifacts, we hold out 400 naturally noisy crisis tweets "
        "(Noisy_400) excluded from the raw mining pool by exact tweet ID (401 raw rows removed from 269,614, leaving "
        "269,213 raw pool tweets). We also prepare a manually cleaned counterpart (NoisyClean) of the same 400 tweets "
        "to isolate character-typo effects from broader domain shift."
    )
    add_body_p(
        doc,
        "Two annotators independently tagged entity spans on all 400 tweets in Noisy_400. Exact tweet-level entity-set "
        "agreement is 229/400 (57.25%). Entity-level span F1 between annotators reaches 85.39% for EVE (TP = 371, "
        "A1-only = 48, A2-only = 79), 64.68% for LOC (TP = 217, A1-only = 80, A2-only = 157), and 81.42% for ORG "
        "(TP = 92, A1-only = 20, A2-only = 22), yielding 77.01% micro span F1 and 77.16% macro span F1. "
        "Lower LOC agreement reflects boundary ambiguity in multi-token street and administrative phrases. "
        "We further audit near-duplicates using word-level Jaccard similarity (≥ 0.80): cross-split overlap against "
        "train is 2/414 (0.48%) in test_clean, 1/416 (0.24%) in val, and 10/400 (2.50%) in Noisy_400 "
        "(0/400 vs. val, 2/400 vs. test_clean). Against the 269,213-row raw pool, 82.89% of train, 82.93% of val, "
        "83.57% of test_clean, and 8.75% (35/400) of Noisy_400 share a near-duplicate tweet."
    )

    add_ieee_table(
        doc,
        "TABLE I. CRISIS-TWEET SPLITS AND NEAR-DUPLICATE AUDIT (JACCARD ≥ 0.80)",
        ["Split", "Tweets", "Overlap vs. Train", "Overlap vs. Pool", "Role"],
        [
            ["train", "3,320", "—", "2,752 (82.89%)", "Fine-tuning"],
            ["val", "416", "1 (0.24%)", "345 (82.93%)", "Model selection"],
            ["test_clean", "414", "2 (0.48%)", "346 (83.57%)", "In-domain clean"],
            ["Noisy_400", "400", "10 (2.50%)", "35 (8.75%)", "Natural noise test"],
            ["NoisyClean", "400", "—", "—", "Cleaned counterpart"],
        ],
        [0.68, 0.42, 0.68, 0.72, 0.75],
        font_pt=6.8
    )

    add_ieee_h2(doc, "B. Filtered Error Mining and Human Consensus Audit")
    add_body_p(
        doc,
        "Using canonical entity tokens extracted from the training vocabulary, we scan the 269,213 raw crisis tweets "
        "for single-edit character variants (edit distance 1–2, plus character elongation). To curb false collisions "
        "with everyday Indonesian words, each candidate must satisfy three criteria: (1) it does not appear in a "
        "37,348-word standard Indonesian lexicon (including 29,596 KBBI root words); (2) token length is at least 5 "
        "characters; and (3) at least one class-specific context cue occurs within a ±2 token window (full cue lists "
        "are reported in Appendix A). This yields 1,518 mined token occurrences across 784 unique variants "
        "(LOC = 1,354, ORG = 97, EVE = 67)."
    )
    add_body_p(
        doc,
        "Two annotators audited a stratified 210-item sample (EVE = 45, ORG = 65, LOC = 100) to judge whether each "
        "mined pair represents a genuine typo of the target entity. Annotator 1 marked 116/210 (55.24%) valid and "
        "Annotator 2 marked 127/210 (60.48%) valid, achieving 197/210 (93.81%) raw agreement and Cohen's κ = 0.8734. "
        "Under strict consensus (both annotators agree valid), 115/210 pairs (54.8%) pass validation. "
        "Because LOC dominates the raw mined pool (89.2% of 1,518 tokens), pool-weighted overall precision is 38.28%. "
        "We test independence between entity class and six edit operations (Deletion, Insertion, QWERTY_Sub, Other_Sub, "
        "Transposition, Elongation) using Monte-Carlo exact chi-square (B = 50,000) to handle sparse cells."
    )

    add_ieee_h2(doc, "C. Entity-Specific Augmentation Algorithm")
    add_body_p(
        doc,
        "Given the empirical conditional operation distribution P(o|c) for entity class c ∈ {EVE, LOC, ORG}, "
        "Algorithm 1 generates k augmented copies per training sentence. At default settings (r = 0.70, k = 2), "
        "entity-specific augmentation triples training updates relative to a 5-epoch unaugmented baseline. "
        "To separate augmentation effects from extra optimization steps, our primary IndoBERT comparison adds a "
        "step-matched unaugmented control (NoAug_15ep_StepMat: 3,120 steps vs. EntitySpecific_k2: 3,115 steps; "
        "NoAug_5ep: 1,040 steps)."
    )
    add_mono_block(
        doc,
        [
            "Input: Training BIO sentences D, rate r=0.70, copies k=2, P(o|c)",
            "Output: Augmented dataset D_aug = D",
            "for each sentence s in D:",
            "  for copy = 1 .. k:",
            "    s' <- copy(s)",
            "    for each token (w, tag) in s':",
            "      c <- entity_class(tag)  # EVE, LOC, or ORG",
            "      if c != None and len(w) >= 4 and rand() < r:",
            "        op ~ Categorical(P(o|c))",
            "        w' <- apply_edit(w, op)  # del/ins/qwerty/sub/trans/elong",
            "        s'.replace(w, w')  # preserve BIO tag unchanged",
            "    append s' to D_aug",
            "return D_aug",
        ],
        title="Algorithm 1. Entity-Specific Typo Augmentation"
    )

    add_ieee_h2(doc, "D. Models, Baselines, and Statistical Protocol")
    add_body_p(
        doc,
        "Our primary encoder is IndoBERT (indobenchmark/indobert-base-p1, batch size 16, learning rate 3×10⁻⁵, "
        "max length 128) trained across five seeds [42, 123, 456, 789, 1024]. For cross-backbone replication "
        "(three seeds [42, 123, 456]), we evaluate IndoBERTweet [8], IndoLEM IndoBERT [7], IndoNLU IndoBERT [6], "
        "and tokenization-free CANINE-c [20] (google/canine-c, max length 256, fp16). Because CANINE is sensitive "
        "to learning rate, we conduct a full 18-run LR sweep across lr ∈ {5×10⁻⁵, 1×10⁻⁴, 2×10⁻⁴} × {NoAug, ES k=2} "
        "× 3 seeds. As a zero-shot span baseline, we run deterministic GLiNER (urchade/gliner_multi-v2.1) with "
        "prompts {'event', 'location', 'organization'}, confidence threshold 0.5, and greedy non-overlapping BIO mapping."
    )
    add_body_p(
        doc,
        "To test whether fixing input text beats injecting noise, we evaluate strong Normalize-First inference "
        "baselines across three seeds using (a) raw Noisy_400, (b) Salsabila et al. [12] Colloquial Indonesian Lexicon "
        "lookup, and (c) KBBI + training-vocabulary edit-distance-1 spell correction. All statistical claims use "
        "two-sided paired t-tests (n = 5 seeds) with Holm-Bonferroni correction and sentence-level paired bootstrap "
        "(B = 10,000 resamples over 5-seed average predictions)."
    )

    # ========================
    # IV. RESULTS & ANALYSIS
    # ========================
    add_ieee_h1(doc, "IV. RESULTS AND ANALYSIS")

    add_ieee_h2(doc, "A. Human Audit Precision and Class-Dependence Test (RQ1)")
    add_body_p(
        doc,
        "Table II summarizes the 210-item dual-annotator audit with 95% Wilson confidence intervals. "
        "Strict consensus precision is high for EVE (82.2%) and moderate for ORG (67.7%), but drops sharply for "
        "LOC (34.0%) because the context-cue list includes broad Indonesian prepositions ('di', 'ke', 'dari') "
        "that co-occur with non-location words. Weighting by raw pool volume (LOC = 1,354, ORG = 97, EVE = 67) "
        "yields an estimated pool-level precision of 38.28%."
    )
    add_ieee_table(
        doc,
        "TABLE II. DUAL-ANNOTATOR VALIDATION PRECISION (N = 210, κ = 0.8734)",
        ["Class", "Sample n", "A1 Valid", "A2 Valid", "Consensus (95% CI)"],
        [
            ["EVE", "45", "38 (84.4%)", "39 (86.7%)", "37 / 45 = 82.2% (68.7–90.7%)"],
            ["ORG", "65", "44 (67.7%)", "48 (73.8%)", "44 / 65 = 67.7% (55.6–77.8%)"],
            ["LOC", "100", "34 (34.0%)", "40 (40.0%)", "34 / 100 = 34.0% (25.5–43.7%)"],
            ["**Sample Total**", "**210**", "**116 (55.2%)**", "**127 (60.5%)**", "**115 / 210 = 54.8% (48.0–61.4%)**"],
            ["Pool-Weighted", "1,518", "—", "—", "38.28% (LOC-dominated)"],
        ],
        [0.64, 0.42, 0.56, 0.56, 1.07],
        font_pt=6.7
    )

    add_body_p(
        doc,
        "On raw unvalidated counts, chi-square tests appear strongly significant for both token occurrences "
        "(N = 1,518, χ² = 67.83, df = 10, V = 0.149, p_MC = 0.00005) and unique variants (N = 784, χ² = 36.71, "
        "df = 10, V = 0.153, p_MC = 0.00040). However, when restricted strictly to the 115 human-validated consensus "
        "typos (Table III), class dependence vanishes completely: χ² = 9.51, df = 10, V = 0.203, min expected = 0.89 "
        "(8/18 cells < 5), p_asym = 0.4841, and p_MC = 0.5022. Across all three classes, Deletion accounts for "
        "40.5%–47.1% of validated typos, followed by Insertion (17.6%–21.6%) and QWERTY substitution (14.7%–22.7%). "
        "Thus, apparent class specificity in raw mined data is largely an artifact of false-positive collisions."
    )
    add_ieee_table(
        doc,
        "TABLE III. VALIDATED-ONLY P(o|c) ON CONSENSUS TYPOS (N = 115, p_MC = 0.502)",
        ["Edit Operation", "EVE (n=37)", "LOC (n=34)", "ORG (n=44)"],
        [
            ["Deletion", "40.5% (15)", "47.1% (16)", "43.2% (19)"],
            ["Insertion", "21.6% (8)", "17.6% (6)", "18.2% (8)"],
            ["QWERTY Sub", "18.9% (7)", "14.7% (5)", "22.7% (10)"],
            ["Other Sub", "16.2% (6)", "17.6% (6)", "4.5% (2)"],
            ["Transposition", "0.0% (0)", "0.0% (0)", "6.8% (3)"],
            ["Elongation", "2.7% (1)", "2.9% (1)", "4.5% (2)"],
        ],
        [0.95, 0.76, 0.76, 0.78],
        font_pt=7.0
    )

    add_ieee_h2(doc, "B. Step-Matched IndoBERT Control and Bootstrap Tests (RQ2)")
    add_body_p(
        doc,
        "Table IV presents our five-seed step-matched IndoBERT evaluation. Extra training steps without augmentation "
        "(NoAug_15ep_StepMat, 3,120 steps) leave performance virtually unchanged relative to NoAug_5ep (+0.39 F1 clean, "
        "p_Holm = 0.319; +0.15 F1 Noisy_400, p_Holm = 0.682). In contrast, entity-specific augmentation (ES k=2, "
        "3,115 steps) significantly degrades clean-text F1 by −1.40 points vs. NoAug_15ep (t = −5.59, p_Holm = 0.0151) "
        "and −1.01 vs. NoAug_5ep (t = −3.83, p_Holm = 0.0373). On Noisy_400, ES k=2 drops −1.70 points vs. NoAug_15ep "
        "(t = −3.62, p_raw = 0.0224, p_Holm = 0.0671) and −1.55 vs. NoAug_5ep (p_Holm = 0.1470). "
        "Sentence-level paired bootstrap (B = 10,000, Fig. 2a) confirms these point drops: ES k=2 − NoAug_15ep is "
        "−1.56 F1 (95% CI [−3.11, +0.07], p_boot = 0.0616). Removing the 10 near-duplicate tweets (N = 390) shifts "
        "strict span macro-F1 uniformly downward by only 0.18–0.22 points (NoAug_5ep 55.93 → 55.75; NoAug_15ep "
        "56.02 → 55.84; ES k=2 54.46 → 54.24), leaving every ranking intact."
    )
    add_ieee_table(
        doc,
        "TABLE IV. STEP-MATCHED 5-SEED INDOBERT RESULTS (MEAN ± SD MACRO-F1)",
        ["Condition", "Steps", "Clean", "Noisy_400", "NoisyClean"],
        [
            ["NoAug_5ep", "1,040", "81.18 ± 0.44", "55.77 ± 1.21", "55.57 ± 1.27"],
            ["**NoAug_15ep_StepMat**", "**3,120**", "**81.57 ± 0.78**", "**55.92 ± 0.54**", "**55.71 ± 0.57**"],
            ["EntitySpecific_k2", "3,115", "80.17 ± 0.75", "54.22 ± 0.76", "53.96 ± 0.75"],
        ],
        [1.10, 0.42, 0.58, 0.58, 0.57],
        font_pt=6.8
    )

    add_ieee_figure(
        doc, FIG2,
        "Fig. 2. (a) Sentence-level paired bootstrap differences (B = 10,000, 5-seed average) on Noisy_400. "
        "(b) Strong Normalize-First inference baselines (3 seeds, Mean ± SD) comparing unaugmented NoAug against ES (k=2).",
        width_in=3.26
    )

    add_ieee_h2(doc, "C. Cross-Backbone Replication and Strong Normalize-First Baselines")
    add_body_p(
        doc,
        "The negative effect of entity-specific augmentation replicates consistently across every subword encoder "
        "(Table V): IndoBERTweet drops from 55.64% to 53.42% on Noisy_400, IndoLEM drops from 56.77% to 53.76%, and "
        "IndoNLU drops from 56.05% to 53.13%. Deterministic zero-shot GLiNER achieves 54.18% on Noisy_400 "
        "(EVE 51.27%, LOC 53.93%, ORG 57.33%), outperforming its own clean-text score (46.08%; ORG 32.57%). "
        "Manual inspection indicates this anomaly reflects label-schema mismatch on formal news-style ORG mentions "
        "in test_clean (such as multi-word administrative phrases) versus short, recognizable agencies in Noisy_400."
    )
    add_ieee_table(
        doc,
        "TABLE V. CROSS-BACKBONE & ZERO-SHOT COMPARISON (3 SEEDS EXCEPT GLINER)",
        ["Backbone / Cond.", "Clean", "Noisy_400", "NoisyClean"],
        [
            ["IndoBERTweet NoAug", stats[("ib_tweet", "No_Augmentation")]["clean"], stats[("ib_tweet", "No_Augmentation")]["noisy"], stats[("ib_tweet", "No_Augmentation")]["nclean"]],
            ["IndoBERTweet ES k=2", stats[("ib_tweet", "Entity_Specific_v3")]["clean"], stats[("ib_tweet", "Entity_Specific_v3")]["noisy"], stats[("ib_tweet", "Entity_Specific_v3")]["nclean"]],
            ["IndoLEM NoAug", stats[("ib_lem", "No_Augmentation")]["clean"], stats[("ib_lem", "No_Augmentation")]["noisy"], stats[("ib_lem", "No_Augmentation")]["nclean"]],
            ["IndoLEM ES k=2", stats[("ib_lem", "Entity_Specific_v3")]["clean"], stats[("ib_lem", "Entity_Specific_v3")]["noisy"], stats[("ib_lem", "Entity_Specific_v3")]["nclean"]],
            ["IndoNLU NoAug", stats[("ib_nlu", "No_Augmentation")]["clean"], stats[("ib_nlu", "No_Augmentation")]["noisy"], stats[("ib_nlu", "No_Augmentation")]["nclean"]],
            ["IndoNLU ES k=2", stats[("ib_nlu", "Entity_Specific_v3")]["clean"], stats[("ib_nlu", "Entity_Specific_v3")]["noisy"], stats[("ib_nlu", "Entity_Specific_v3")]["nclean"]],
            ["CANINE NoAug (3e-5*)", stats[("canine", "No_Augmentation")]["clean"], stats[("canine", "No_Augmentation")]["noisy"], stats[("canine", "No_Augmentation")]["nclean"]],
            ["CANINE ES k=2 (3e-5*)", stats[("canine", "Entity_Specific_v3")]["clean"], stats[("canine", "Entity_Specific_v3")]["noisy"], stats[("canine", "Entity_Specific_v3")]["nclean"]],
            ["GLiNER (determ., 0-shot)", "46.08", "54.18", "54.37"],
        ],
        [1.18, 0.69, 0.69, 0.69],
        font_pt=6.7
    )

    add_body_p(
        doc,
        "As shown in Table VI and Fig. 2b, applying Salsabila et al. [12] colloquial normalization or KBBI+train "
        "Edit-1 spell correction at inference time produces at most marginal shifts (+0.21 F1 for NoAug with Salsabila; "
        "+0.30 F1 for ES k=2 with KBBI Edit-1), and unaugmented NoAug still beats ES k=2 by 2.05–3.12 F1 across "
        "every normalization pipeline."
    )
    add_ieee_table(
        doc,
        "TABLE VI. STRONG NORMALIZE-FIRST BASELINES ON NOISY_400 (3 SEEDS, MEAN ± SD)",
        ["Inference Pipeline", "NoAug (5 ep)", "EntitySpecific (k=2)", "Diff (ES − NoAug)"],
        [
            ["Raw Noisy_400", "56.36 ± 1.24", "53.99 ± 0.50", "−2.37"],
            ["Salsabila (2018) [12]", "56.57 ± 1.01", "53.45 ± 0.84", "−3.12"],
            ["KBBI + Train Edit-1", "56.34 ± 1.21", "54.29 ± 0.40", "−2.05"],
        ],
        [1.05, 0.72, 0.80, 0.68],
        font_pt=6.8
    )

    add_ieee_h2(doc, "D. CANINE-c Learning-Rate Tuning (18 Runs)")
    add_body_p(
        doc,
        "Because character-level encoders often require higher learning rates than subword models, we tuned "
        "CANINE-c across three learning rates (Table VII, Fig. 3a). At lr = 5×10⁻⁵, NoAug peaks at 51.36 ± 3.06% "
        "on Noisy_400 while ES k=2 achieves 50.55 ± 0.28% (−0.81 F1). At lr = 1×10⁻⁴, ES k=2 edges ahead slightly "
        "(51.10 ± 0.62% vs. 50.54 ± 0.43%, +0.56 F1) and improves clean F1 (77.26% vs. 75.68%). At lr = 2×10⁻⁴, "
        "unaugmented CANINE destabilizes sharply (43.23 ± 3.79%), whereas ES k=2 degrades more gradually (49.06 ± 1.37%). "
        "Comparing best-tuned configurations, however, ES k=2 (51.10%) still trails NoAug (51.36%) by −0.26 F1, "
        "indicating that noise augmentation acts primarily as a variance stabilizer at aggressive learning rates rather "
        "than raising peak noisy robustness."
    )
    add_ieee_table(
        doc,
        "TABLE VII. CANINE-C LEARNING-RATE TUNING (18 RUNS, 3 SEEDS, FP16)",
        ["LR", "Condition", "Clean", "Noisy_400", "NoisyClean"],
        [
            ["5e-5", "NoAug", "76.27 ± 1.12", "**51.36 ± 3.06**", "51.21 ± 3.02"],
            ["5e-5", "ES (k=2)", "76.95 ± 1.05", "50.55 ± 0.28", "50.37 ± 0.17"],
            ["1e-4", "NoAug", "75.68 ± 0.79", "50.54 ± 0.43", "50.37 ± 0.32"],
            ["1e-4", "ES (k=2)", "77.26 ± 1.57", "51.10 ± 0.62", "50.81 ± 0.61"],
            ["2e-4", "NoAug", "68.53 ± 2.17", "43.23 ± 3.79", "43.29 ± 3.79"],
            ["2e-4", "ES (k=2)", "76.58 ± 1.55", "49.06 ± 1.37", "48.86 ± 1.39"],
        ],
        [0.42, 0.56, 0.75, 0.77, 0.75],
        font_pt=6.7
    )

    add_ieee_figure(
        doc, FIG3,
        "Fig. 3. (a) CANINE-c learning-rate sweep on Noisy_400 (n = 3 seeds, Mean ± SD). "
        "(b) Validated-only P(o|c) conditional shares across EVE (n = 37), LOC (n = 34), and ORG (n = 44) "
        "consensus typos (Monte-Carlo exact χ² = 9.51, p_MC = 0.502).",
        width_in=3.26
    )

    add_ieee_h2(doc, "E. Hyperparameter Sensitivity and Event Held-Out Transfer (RQ3)")
    add_body_p(
        doc,
        "Table VIII-A isolates augmentation intensity across corruption rate r and copy count k on IndoNLU IndoBERT "
        "(3 seeds). Milder corruption (r = 0.70, k = 1: 54.78% Noisy_400) outperforms heavy duplication (r = 0.70, k = 3: "
        "52.86%), yet no configuration matches unaugmented NoAug (56.05%). Separately, Table VIII-B reports clean-text "
        "cross-event transfer (Fire → Non-Fire, RQ3). Overall Non-Fire clean macro-F1 remains low (~44–45%) for both "
        "NoAug and ES k=2 because unseen event triggers fail to generalize from fire-only training, with slight mixed "
        "shifts by incident category (earthquake GEM rises while fire/accident KEB and KEC drop)."
    )
    add_ieee_table(
        doc,
        "TABLE VIII-A. AUGMENTATION SENSITIVITY (INDONLU, 3 SEEDS, MEAN ± SD)",
        ["Setting", "Clean", "Noisy_400", "NoisyClean"],
        stats["sens"],
        [1.04, 0.73, 0.74, 0.74],
        font_pt=6.7
    )
    add_ieee_table(
        doc,
        "TABLE VIII-B. EVENT HELD-OUT CLEAN TRANSFER (FIRE TRAIN → NON-FIRE, 3 SEEDS)",
        ["Condition", "NonFire All", "GEM (Quake)", "KEB (Fire)", "KEC (Acc.)"],
        stats["eh"],
        [0.95, 0.58, 0.60, 0.56, 0.56],
        font_pt=6.5
    )

    add_ieee_h2(doc, "F. Error Breakdown and Qualitative Hashtag Failures")
    add_body_p(
        doc,
        "Table IX quantifies token-level error types on Noisy_400. Entity-specific augmentation increases missed "
        "entities (524 → 534), wrong-type predictions (39 → 45), and false positives (45 → 59), while leaving boundary "
        "errors essentially unchanged (89 → 88). Qualitative inspection shows that crisis hashtags such as "
        "#InfoBanten (NOISY-002), #Kecelakaan #Medan #Brastagi (NOISY-003), and #JAKARTA #KECELAKAAN #MargaMandalasakti "
        "(NOISY-013) are repeatedly missed by IndoBERT regardless of character-level augmentation. This explains why "
        "both typo injection and dictionary normalization yield limited gains on Noisy_400: entity recall is dominated "
        "by unsegmented hashtags, abbreviations, and rare location/agency strings rather than isolated single-edit typos."
    )
    add_ieee_table(
        doc,
        "TABLE IX. ERROR BREAKDOWN ON NOISY_400 (COUNTS, INDOBERT)",
        ["Error Category", "NoAug", "EntitySpecific (k=2)", "Change"],
        [
            ["Missed Entity (FN)", "524", "534", "+10"],
            ["Wrong Entity Type", "39", "45", "+6"],
            ["Boundary Error", "89", "88", "−1"],
            ["False Positive (FP)", "45", "59", "+14"],
        ],
        [1.15, 0.62, 0.88, 0.60],
        font_pt=6.9
    )

    # ========================
    # V. DISCUSSION
    # ========================
    add_ieee_h1(doc, "V. DISCUSSION")
    add_body_p(
        doc,
        "Three practical takeaways emerge from our controlled negative findings. First, raw-pool error mining without "
        "human validation creates illusory class differences: false collisions between colloquial Indonesian words and "
        "LOC entity candidates inflated raw pool volume (89.2% LOC) and produced highly significant chi-square p-values "
        "that vanished completely once false positives were audited (p_MC = 0.502). Future noise-mining pipelines should "
        "report both sample-level and pool-weighted consensus precision before claiming class-conditional noise patterns."
    )
    add_body_p(
        doc,
        "Second, step-matched evaluation is essential when comparing augmented and unaugmented runs. Without controlling "
        "for extra updates, noise injection can appear to regularize training when it merely alters optimization dynamics. "
        "Across our step-matched IndoBERT control, three additional subword backbones, and best-tuned CANINE-c models, "
        "injecting entity-only typos consistently harmed clean precision and failed to raise peak noisy F1. Because "
        "corruption was applied only to entity spans (EVE, LOC, ORG) and never to O tokens, the encoder likely learned "
        "a spurious correlation between corrupted subwords and entity boundaries, consistent with the +14 jump in false "
        "positives observed in Table IX."
    )
    add_body_p(
        doc,
        "Third, Indonesian crisis NER error analysis points away from isolated character-typo engineering toward "
        "structural preprocessing and domain representation: splitting camel-cased and compound crisis hashtags, "
        "expanding gazetteer/agency coverage for rare LOC and ORG mentions, and adapting span-based generalist encoders "
        "such as GLiNER with task-specific fine-tuning."
    )

    # ========================
    # VI. LIMITATIONS & ETHICS
    # ========================
    add_ieee_h1(doc, "VI. LIMITATIONS AND ETHICS")
    add_body_p(
        doc,
        "Several limitations bound our conclusions. First, the human-validated consensus typo sample contains N = 115 "
        "pairs (37 EVE, 34 LOC, 44 ORG), yielding limited statistical power for rare edit operations such as transposition "
        "and elongation (8/18 contingency cells have expected count < 5). Second, our LOC context cues include broad "
        "Indonesian prepositions ('di', 'ke', 'dari'), which reduced LOC mining precision to 34.0%. Third, while "
        "Noisy_400 reflects authentic Twitter/X noise, it contains 400 tweets from a single dataset family; broader "
        "multi-disaster benchmarks are needed to test external validity. Finally, in compliance with Twitter/X platform "
        "terms and research ethics, our public repository releases tweet IDs, scripts, aggregated CSV outputs, and "
        "model configurations rather than redistributing raw tweet text; users reconstructing the corpus should obtain "
        "tweet text under the original dataset license [1]."
    )

    # ========================
    # VII. CONCLUSION
    # ========================
    add_ieee_h1(doc, "VII. CONCLUSION")
    add_body_p(
        doc,
        "We evaluated whether entity-conditioned empirical typo augmentation mined from 269,213 raw Indonesian crisis "
        "tweets improves NER robustness on naturally noisy social media text. Dual-annotator validation (κ = 0.8734) "
        "revealed 54.8% sample consensus precision (38.3% pool-weighted), and Monte-Carlo exact testing on validated "
        "typos showed no statistically reliable difference in edit-operation distributions across EVE, LOC, and ORG "
        "(p_MC = 0.502). Across five-seed step-matched IndoBERT training, three cross-backbone replications, "
        "normalization-first baselines, and an 18-run CANINE-c learning-rate sweep, entity-specific augmentation "
        "consistently failed to outperform unaugmented training on noisy tweets while degrading clean-text accuracy. "
        "Error analysis indicates that future Indonesian crisis NER improvements should prioritize hashtag segmentation, "
        "diverse gazetteer coverage, and better recall of rare organizations rather than synthetic or mined single-edit "
        "entity typos."
    )

    # ========================
    # APPENDIX A: CONTEXT_CUES
    # ========================
    add_ieee_h1(doc, "APPENDIX A. CONTEXT CUE LISTS FOR FILTERED MINING")
    add_body_p(
        doc,
        "Exact ±2-token context cue sets used in the filtered mining pipeline (lowercased token matching). "
        "Overly broad prepositions ('di', 'ke', 'dari') in LOC explain the lower LOC mining precision reported in Table II.",
        size_pt=8.3, space_after=2.0
    )
    add_mono_block(
        doc,
        [
            "EVE: terjadi, kejadian, peristiwa, bencana, musibah, insiden,",
            "  akibat, melanda, menimpa, dilanda, diterjang, diguncang,",
            "  mengguncang, menghantam, hantam, evakuasi, korban, tewas,",
            "  meninggal, luka, rusak, padam, padamkan, pemadaman,",
            "  mengungsi, pengungsi, waspada, siaga, darurat, tanggap,",
            "  peringatan, dini, susulan, mengalami, dilaporkan",
            "LOC: di, ke, dari, wilayah, daerah, kawasan, lokasi, tempat,",
            "  jalan, jl, jln, tol, desa, ds, kelurahan, kel, kecamatan,",
            "  kec, kabupaten, kab, kota, provinsi, prov, rt, rw, km,",
            "  simpang, perempatan, pertigaan, bundaran, depan, belakang,",
            "  sekitar, arah, menuju, perbatasan, pusat, lintas, ruas,",
            "  area, zona, sepanjang, tepi",
            "ORG: oleh, pihak, petugas, tim, anggota, relawan, personel,",
            "  bpbd, bnpb, bmkg, basarnas, pmi, polri, polres, polsek,",
            "  polda, tni, kodim, koramil, damkar, dishub, pln, kai,",
            "  jasamarga, kementerian, pemda, pemkot, pemkab, pemprov,",
            "  dinas, rsud, puskesmas, sar, tagana, satpol, kepala,",
            "  humas, jubir, imbau, mengimbau, kerahkan, turunkan",
        ]
    )

    # ========================
    # REFERENCES (Clean, verified, sequentially ordered IEEE — [34] deleted, 15 fixes, 5 new core papers)
    # ========================
    add_ieee_h1(doc, "REFERENCES")
    refs = [
        'A. D. P. Ariyanto, D. Purwitasari, B. Amaliah, C. Fatichah, M. G. Taqiuddin, and Haikal, "Annotated data for semantic role labeling of crisis events in Indonesian Tweets," Data in Brief, vol. 61, p. 111688, Aug. 2025, doi: 10.1016/j.dib.2025.111688.',
        'M. N. Alzamzami, N. Z. Dina, A. A. Firdaus, Y. A. Sari, and S. Bachri, "Multiclass classification and spatial clustering of disaster tweets for humanitarian awareness," J. Inf. Syst. Eng. Bus. Intell., vol. 12, no. 3, pp. 824–840, 2026, doi: 10.20473/jisebi.12.3.824-840.',
        'A. S. Girsang and B. K. Noveta, "Six classes named entity recognition for mapping location of Indonesia natural disasters from twitter data," Int. J. Intell. Comput. Cybern., vol. 17, no. 2, pp. 395–414, 2024, doi: 10.1108/IJICC-09-2023-0251.',
        'A. D. P. Ariyanto, H. Pradana, D. Purwitasari, et al., "A web-based disaster monitoring from tweets using event classification and named entity recognition," in Proc. ICITISEE, Dec. 2025, pp. 158–163, doi: 10.1109/ICITISEE68184.2025.11355025.',
        'W. L. Seow, I. Chaturvedi, A. Hogarth, R. Mao, and E. Cambria, "A review of named entity recognition: from learning methods to modelling paradigms and tasks," Artif. Intell. Rev., vol. 58, no. 10, p. 315, Jul. 2025, doi: 10.1007/s10462-025-11321-8.',
        'B. Wilie et al., "IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding," in Proc. AACL-IJCNLP, 2020, pp. 843–857, doi: 10.18653/v1/2020.aacl-main.85.',
        'F. Koto, A. Rahimi, J. H. Lau, and T. Baldwin, "IndoLEM and IndoBERT: A benchmark dataset and pre-trained language model for Indonesian NLP," in Proc. COLING, 2020, pp. 757–770, doi: 10.18653/v1/2020.coling-main.66.',
        'F. Koto, J. H. Lau, and T. Baldwin, "IndoBERTweet: A pretrained language model for Indonesian Twitter with effective domain-specific vocabulary initialization," in Proc. EMNLP, 2021, pp. 10660–10668, doi: 10.18653/v1/2021.emnlp-main.833.',
        'Y. Belinkov and Y. Bisk, "Synthetic and natural noise both break neural machine translation," in Proc. ICLR, 2018, arXiv:1711.02173.',
        'V. Karpukhin, O. Levy, J. Eisenstein, and M. Ghazvininejad, "Training on synthetic noise improves robustness to natural noise in machine translation," in Proc. 5th Workshop Noisy User-generated Text (W-NUT), Hong Kong, China: ACL, 2019, pp. 42–47, doi: 10.18653/v1/D19-5506.',
        'D. Pruthi, B. Dhingra, and Z. C. Lipton, "Combating adversarial misspellings with robust word recognition," in Proc. 57th Annu. Meeting ACL, Florence, Italy: ACL, 2019, pp. 5582–5591, doi: 10.18653/v1/P19-1561.',
        'N. A. Salsabila et al., "Colloquial Indonesian lexicon," in Proc. Int. Conf. Asian Lang. Process. (IALP), 2018, pp. 235–240, doi: 10.1109/IALP.2018.8629151.',
        'M. Namysl, S. Behnke, and J. Köhler, "NAT: Noise-aware training for robust neural sequence labeling," in Proc. 58th Annu. Meeting ACL, 2020, pp. 1501–1517, doi: 10.18653/v1/2020.acl-main.138.',
        'M. Namysl, S. Behnke, and J. Köhler, "Empirical error modeling improves robustness of noisy neural sequence labeling," in Findings ACL-IJCNLP, 2021, pp. 314–329, doi: 10.18653/v1/2021.findings-acl.27.',
        'A. V. N. M. Hemateja et al., "Novel data augmentation for named entity recognition," Int. J. Speech Technol., vol. 26, no. 4, pp. 869–878, Nov. 2023, doi: 10.1007/s10772-023-10055-8.',
        'Y. Huang, Y. Gao, and C. Ren, "A survey of data augmentation in named entity recognition," Neurocomputing, vol. 651, p. 130856, Oct. 2025, doi: 10.1016/j.neucom.2025.130856.',
        'W. Liu and X. Cui, "Improving named entity recognition for social media with data augmentation," Appl. Sci., vol. 13, no. 9, p. 5360, Apr. 2023, doi: 10.3390/app13095360.',
        'X. Dai and H. Adel, "An analysis of simple data augmentation for named entity recognition," in Proc. COLING, 2020, pp. 3861–3867, doi: 10.18653/v1/2020.coling-main.343.',
        'Y. Chai, H. Xie, and J. S. Qin, "Text data augmentation for large language models: a comprehensive survey of methods, challenges, and opportunities," Artif. Intell. Rev., vol. 59, no. 1, art. 35, Dec. 2025, doi: 10.1007/s10462-025-11405-5.',
        'J. H. Clark, D. Garrette, I. Turc, and J. Wieting, "CANINE: Pre-training an efficient tokenization-free encoder for language representation," Trans. Assoc. Comput. Linguist., vol. 10, pp. 73–91, 2022, doi: 10.1162/tacl_a_00448.',
        'U. Zaratiana, N. Tomeh, P. Holat, and T. Charnois, "GLiNER: Generalist model for named entity recognition using bidirectional transformer," in Proc. NAACL, 2024, pp. 5364–5376, doi: 10.18653/v1/2024.naacl-long.300.',
        'A. R. Lubis and M. K. M. Nasution, "Twitter data analysis and text normalization in collecting standard word," J. Appl. Eng. Technol. Sci. (JAETS), Jun. 2023. [Online]. Available: https://journal.yrpipku.com/index.php/jaets/article/view/1991',
        'D. Ignasius, I. N. Dewi, M. B. C. Norman, and R. R. Sani, "Medical named entity recognition from Indonesian health-news using BiLSTM-CRF with static and contextual embeddings," J. Appl. Inform. Comput. (JAIC), vol. 9, no. 6, pp. 2974–2985, Dec. 2025, doi: 10.30871/jaic.v9i6.11574.',
        'W. Wongso, D. S. Setiawan, S. Limcorn, and A. Joyoadikusumo, "NusaBERT: Teaching IndoBERT to be multilingual and multicultural," in Proc. 2nd Workshop South East Asian Lang. Process. (SEALP), Jan. 2025, pp. 10–26. [Online]. Available: https://aclanthology.org/2025.sealp-1.2/',
        'M. Fuadi, A. D. Wibawa, and S. Sumpeno, "Robust and efficient Indonesian span-based named entity recognition via compact GLiNER: Towards enhanced retrieval-augmented generation," Eng. Technol. Appl. Sci. Res., vol. 16, no. 3, pp. 36225–36232, Jun. 2026, doi: 10.48084/etasr.18482.',
        'N. U. Muchtar, D. Arifianto, and R. Umilasari, "Performance analysis of transformers for named entity recognition (NER) using IndoBERT on Indonesian political video transcripts" [in Indonesian], Discovery: J. Ilmu Pengetahuan, vol. 10, no. 2, pp. 180–199, Oct. 2025, doi: 10.33752/discovery.v10i2.10133.',
        'M. Hasnawi, W. Astuti, A. Puspitasari, N. Kurniati, and D. Indra, "IndoBERT-based named entity recognition using transformer model for Indonesian waste bank data processing," J. Tek. Inform. (JUTIF), vol. 7, no. 4, pp. 3302–3316, Aug. 2026, doi: 10.52436/1.jutif.2026.7.4.5215.',
        'R. Budianoor and S. W. Saputro, "Quantifying the impact of text preprocessing on IndoBERT fine-tuning performance," JCTA, May 2026, doi: 10.62411/jcta.15980.',
        'Z. Hu, W. Hou, and X. Liu, "Deep learning for named entity recognition: a survey," Neural Comput. Appl., vol. 36, no. 16, pp. 8995–9022, Mar. 2024, doi: 10.1007/s00521-024-09646-6.',
        'G. Sperduti and A. Moreo, "Misspellings in natural language processing: A survey of recent literature," Natural Language Processing, vol. 32, no. 2, pp. 113–159, Mar. 2026, doi: 10.1017/nlp.2026.10020.',
        'H. A. Wibowo et al., "IndoCollex: A testbed for morphological transformation of Indonesian word colloquialism," in Findings ACL-IJCNLP, 2021, pp. 3170–3183, doi: 10.18653/v1/2021.findings-acl.280.',
        'M. F. Adilazuarda, S. Cahyawijaya, G. I. Winata, P. Fung, and A. Purwarianti, "IndoRobusta: Towards robustness against diverse code-mixed Indonesian local languages," arXiv:2311.12405, Nov. 2023, doi: 10.48550/arXiv.2311.12405.',
        'D. Trautner and P. Thomas, "NERQual: Evaluating the robustness of named entity recognition models to data quality issues," in Proc. 11th Workshop Noisy User-generated Text (W-NUT), Budapest, Hungary: ACL, Oct. 2026, pp. 195–209. [Online]. Available: https://aclanthology.org/2026.wnut-1.14/',
        'R. Suwaileh, T. Elsayed, and M. Imran, "IDRISI-RE: A generalizable dataset with benchmarks for location mention recognition on disaster tweets," Inf. Process. Manag., vol. 60, no. 3, p. 103340, 2023, doi: 10.1016/j.ipm.2023.103340.',
        'I. Budi and R. R. Suryono, "Application of named entity recognition method for Indonesian datasets: a review," Bull. Electr. Eng. Inform., vol. 12, no. 2, pp. 969–978, Apr. 2023, doi: 10.11591/eei.v12i2.4529.',
        'Y. Li et al., "A method for named entity recognition in social media texts with syntactically enhanced multiscale feature fusion (SEMFF-NER)," Sci. Rep., vol. 14, art. 28216, Nov. 2024, doi: 10.1038/s41598-024-78948-5.',
        'B. Y. Lin, W. Gao, J. Yan, R. Moreno, and X. Ren, "RockNER: A simple method to create adversarial examples for evaluating the robustness of named entity recognition models," in Proc. EMNLP, 2021, pp. 3728–3737, doi: 10.18653/v1/2021.emnlp-main.302.',
        'T. Kojima, Y. Matsuo, and Y. Iwasawa, "Continual pre-training on character-level noisy texts makes decoder-based language models robust few-shot learners," Trans. Assoc. Comput. Linguist., vol. 13, pp. 831–847, 2025, doi: 10.1162/tacl.a.21.',
        'G. M. Ilham, R. Santoso, S. Lestari, and P. Rosyani, "Implementation of named entity recognition on Indonesian social media text using BiLSTM-CRF" [in Indonesian], J. AI dan SPK, vol. 3, no. 2, pp. 252–257, 2025. [Online]. Available: https://jurnalmahasiswa.com/index.php/aidanspk/article/view/3290',
        'Z. Wang, H. Chen, G. Xu, and M. Ren, "A novel large-language-model-driven framework for named entity recognition," Inf. Process. Manag., vol. 62, no. 3, p. 104054, May 2025, doi: 10.1016/j.ipm.2024.104054.',
        'X. Guo, F. Yu, J. Liu, and W. Lu, "Make context easier: enhancing fine-tuned NER models via LLM-based text rewriting," Electron. Libr., vol. 44, no. 4, pp. 793–819, May 2026, doi: 10.1108/EL-10-2025-0425.',
        'F. Ye et al., "Decomposed two-stage prompt learning for few-shot named entity recognition," Information, vol. 14, no. 5, p. 262, Apr. 2023, doi: 10.3390/info14050262.',
        'Y. Zhang, W. Chen, and L. Ma, "Contrastive learning with Gaussian embeddings and self-attention for few-shot named entity recognition," Appl. Sci., vol. 15, no. 21, p. 11819, Nov. 2025, doi: 10.3390/app152111819.',
        'H. Hwang, Y. Jung, C. Lee, and W. Go, "A nested named entity recognition model robust in few-shot learning environments using label description information," Appl. Sci., vol. 15, no. 15, p. 8255, Jul. 2025, doi: 10.3390/app15158255.',
    ]
    for i, txt in enumerate(refs, start=1):
        add_ref(doc, i, txt)

    os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved: {os.path.abspath(OUT_DOCX)}")

    # Render PDF & contact sheet
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run(
            [
                "libreoffice", f"-env:UserInstallation=file://{lo_profile}",
                "--headless", "--nologo", "--nolockcheck", "--norestore",
                "--convert-to", "pdf", "--outdir", MID_DIR, OUT_DOCX,
            ],
            env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
            timeout=60,
            check=True,
        )
    pdf_path = os.path.join(MID_DIR, os.path.splitext(os.path.basename(OUT_DOCX))[0] + ".pdf")
    pdf = pdfium.PdfDocument(pdf_path)
    tiles = []
    n_pages = len(pdf)
    print(f"Total PDF pages: {n_pages}")
    try:
        cols = 3 if n_pages > 4 else 2
        tw = 720
        for i in range(n_pages):
            im = pdf[i].render(scale=2).to_pil().convert("RGB")
            png_p = os.path.abspath(os.path.join(MID_DIR, f"v4_ieee_page_{i+1}.png"))
            im.save(png_p)
            tiles.append(im.resize((tw, max(1, int(round(im.height * tw / max(1, im.width)))))))
            print(f"Rendered: {png_p}")
    finally:
        pdf.close()

    if len(tiles) >= 2:
        th = max(t.height for t in tiles)
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (tw + 10) + 10, rows * (th + 10) + 10), (64, 64, 64))
        for idx, t in enumerate(tiles):
            sheet.paste(t, (10 + (idx % cols) * (tw + 10), 10 + (idx // cols) * (th + 10)))
        sheet_p = os.path.abspath(os.path.join(MID_DIR, "v4_ieee_contact_sheet.png"))
        sheet.save(sheet_p)
        print(f"Contact sheet: {sheet_p} ({len(tiles)} pages)")


if __name__ == "__main__":
    main()
