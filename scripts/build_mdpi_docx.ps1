# Fill MDPI's Remote Sensing Word template with paper A. Called by scripts/build_mdpi_docx.py,
# which writes the parts (meta.json, body/back/appendix/refs .html). Word runs hidden with macros
# disabled. Paragraphs get MDPI's own styles; figures are embedded, not linked.
param([string]$Template, [string]$Parts, [string]$Out)
$ErrorActionPreference = "Stop"
$cm = 28.3465
$meta = Get-Content "$Parts\meta.json" -Raw -Encoding UTF8 | ConvertFrom-Json

function Set-ParaText($p, [string]$text) {
    $r = $p.Range
    $r.MoveEnd(1, -1) | Out-Null  # keep the paragraph mark, and with it the style
    $r.Text = $text
}
function Get-Plain([string]$html) {
    $t = $html -replace "<[^>]+>", ""
    return [System.Net.WebUtility]::HtmlDecode($t)
}
function Find-Para($doc, [string]$style, [string]$like) {
    foreach ($p in $doc.Paragraphs) {
        if ($p.Style.NameLocal -eq $style -and $p.Range.Text -like $like) { return $p }
    }
    throw "template paragraph not found: $style $like"
}
function Add-Part($w, $doc, [string]$file, $before) {
    # pour an HTML part in front of $before (a paragraph) and return the inserted range
    $src = $w.Documents.Open($file, $false, $true)
    $at = $before.Range.Start
    $r = $doc.Range($at, $at)
    $r.FormattedText = $src.Content.FormattedText
    $src.Close(0)
    return $doc.Range($at, $before.Range.Start)
}

$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.AutomationSecurity = 3  # force-disable macros
$w.Options.CheckSpellingAsYouType = $false
$w.Options.CheckGrammarAsYouType = $false
$keepBorder = $w.Options.DefaultBorderLineWidth  # a user setting; put back at the end
try {
    $d = $w.Documents.Add($Template)

    # --- first page ------------------------------------------------------------------------
    Set-ParaText (Find-Para $d "MDPI_1.1_article_type" "Type of the Paper*") "Article"
    Set-ParaText (Find-Para $d "MDPI_1.2_title" "Title*") $meta.title
    Set-ParaText (Find-Para $d "MDPI_1.3_authornames" "Firstname*") $meta.author
    $aff = Find-Para $d "MDPI_1.6_affiliation" "1*"
    Set-ParaText $aff $meta.affiliation
    $aff.Range.Font.Reset()  # the template's first character is a superscript "1"; drop that run's look
    (Find-Para $d "MDPI_1.6_affiliation" "2*").Range.Delete() | Out-Null
    # one author, so no correspondence line ("`*" is not a literal star in -like, so match the word)
    (Find-Para $d "MDPI_1.6_affiliation" "*Correspondence:*").Range.Delete() | Out-Null
    (Find-Para $d "MDPI_1.7_abstract" "This is an optional section*").Range.Delete() | Out-Null
    $bul = @()
    $absHead = (Find-Para $d "MDPI_1.7_abstract" "Abstract*").Range.Start
    foreach ($p in $d.Paragraphs) {
        if ($p.Range.Start -ge $absHead) { break }
        if ($p.Style.NameLocal -eq "MDPI_3.8_bullet") { $bul += $p }
    }
    if ($bul.Count -ne 4) { throw "expected 4 highlight bullets in the template, found $($bul.Count)" }
    $hl = @($meta.findings) + @($meta.implications)
    for ($k = 0; $k -lt 4; $k++) { Set-ParaText $bul[$k] (Get-Plain $hl[$k]) }
    Set-ParaText (Find-Para $d "MDPI_1.7_abstract" "A single paragraph*") (Get-Plain $meta.abstract)
    $kw = Find-Para $d "MDPI_1.8_keywords" "Keywords:*"
    Set-ParaText $kw ("Keywords: " + $meta.keywords)
    $kr = $kw.Range; $kr.MoveEnd(1, -1) | Out-Null
    $kr.Font.Bold = $false
    $d.Range($kr.Start, $kr.Start + 9).Font.Bold = $true

    # --- drop the template's example body, keep its References heading and closing note -----
    $start = Find-Para $d "MDPI_2.1_heading1" "0. How to Use*"
    $refHead = Find-Para $d "MDPI_2.1_heading1" "References*"
    $d.Range($start.Range.Start, $refHead.Range.Start).Delete() | Out-Null
    $note = Find-Para $d "MDPI_6.3_notes" "Disclaimer*"
    $refHead = Find-Para $d "MDPI_2.1_heading1" "References*"
    $tplRef = Find-Para $d "MDPI_8.1_references" "Author 1, A.B.; Author 2, C.D. Title of the article*"
    $refList = $tplRef.Range.ListFormat.ListTemplate
    $d.Range($refHead.Range.End, $note.Range.Start).Delete() | Out-Null

    # --- pour in our parts -------------------------------------------------------------------
    $refHead = Find-Para $d "MDPI_2.1_heading1" "References*"
    $body = Add-Part $w $d "$Parts\body.html" $refHead
    $back = Add-Part $w $d "$Parts\back.html" $refHead
    $appx = Add-Part $w $d "$Parts\appendix.html" $refHead
    $note = Find-Para $d "MDPI_6.3_notes" "Disclaimer*"
    $refs = Add-Part $w $d "$Parts\refs.html" $note

    # --- styles --------------------------------------------------------------------------------
    $census = @{}
    $prevList = $false
    foreach ($part in @($body, $back, $appx)) {
        foreach ($p in $part.Paragraphs) {
            $name = $p.Style.NameLocal
            $text = $p.Range.Text.Trim()
            $isList = $p.Range.ListFormat.ListType -ne 0
            if ($p.Range.Information(12)) { $style = "MDPI_4.2_table_body" }
            elseif ($name -eq "Heading 2") { $style = "MDPI_2.1_heading1" }
            elseif ($name -eq "Heading 3") { $style = "MDPI_2.2_heading2" }
            elseif ($name -match "^Heading [4-6]") { $style = "MDPI_2.3_heading3" }
            elseif ($p.Range.InlineShapes.Count -gt 0) { $style = "MDPI_5.2_figure" }
            elseif ($text -match "^Figure A?\d+\.") { $style = "MDPI_5.1_figure_caption" }
            elseif ($text -match "^Table A?\d+\.") { $style = "MDPI_4.1_table_caption" }
            elseif ($text -match "^(Supplementary Materials|Author Contributions|Funding|Institutional Review Board Statement|Informed Consent Statement|Data Availability Statement|Acknowledgments|Conflicts of Interest):") { $style = "MDPI_6.2_back_matter" }
            elseif ($text -like "The following abbreviations*") { $style = "MDPI_3.2_text_no_indent" }
            elseif ($isList -and $p.Range.ListFormat.ListString -notmatch "^\w") { $style = "MDPI_3.8_bullet" }  # a bullet, not a number
            elseif ($isList) { $style = "MDPI_3.7_itemize" }
            elseif ($prevList) { $style = "MDPI_3.6_text_after_list" }
            else { $style = "MDPI_3.1_text" }
            if ($isList) { $p.Range.ListFormat.RemoveNumbers() }
            $p.Style = $style
            $p.Range.ParagraphFormat.Reset()  # drop direct formatting from the HTML import
            # the import set a font on every run; take the style's, keep bold and italic
            $p.Range.Font.Name = $p.Style.Font.Name
            $p.Range.Font.Size = $p.Style.Font.Size
            if ($style -eq "MDPI_6.2_back_matter") {  # bold label up to the colon, plain text after
                $p.Range.Font.Bold = $false
                $d.Range($p.Range.Start, $p.Range.Start + $text.IndexOf(":") + 1).Font.Bold = $true
            }
            $census[$style] = 1 + [int]$census[$style]
            $prevList = $isList -and -not $p.Range.Information(12)
        }
    }
    foreach ($p in $refs.Paragraphs) {
        $p.Range.ListFormat.RemoveNumbers()
        $p.Style = "MDPI_8.1_references"
        $p.Range.ParagraphFormat.Reset()
        $p.Range.Font.Name = $p.Style.Font.Name
        $p.Range.Font.Size = $p.Style.Font.Size
        $census["MDPI_8.1_references"] = 1 + [int]$census["MDPI_8.1_references"]
    }
    if ($refList) { $refs.ListFormat.ApplyListTemplate($refList, $false) }

    # --- tables ----------------------------------------------------------------------------------
    $abbr = $null
    foreach ($t in $d.Tables) {
        if ($t.Range.Start -lt $body.Start) { continue }  # the template's own (none left on page 1)
        $first = $t.Cell(1, 1).Range.Text.Trim([char]13, [char]7, ' ')
        $isAbbr = ($t.Range.Start -ge $back.Start -and $t.Range.End -le $back.End)
        if ($isAbbr) { $abbr = $t }
        $t.Borders.Enable = $false
        if (-not $isAbbr) {
            # three-line table, as MDPI sets them: rules above and below the header, and at the end
            $t.Rows.LeftIndent = 0
            $t.AutoFitBehavior(2)
            $t.Rows(1).Range.Font.Bold = $true
            $n = $t.Rows.Count
            foreach ($c in $t.Range.Cells) {  # cell by cell, which also works with merged cells
                $marks = @()
                if ($c.RowIndex -eq 1) { $marks += , @(-1, 6); $marks += , @(-3, 4) }
                if ($c.RowIndex -eq $n) { $marks += , @(-3, 6) }
                foreach ($m in $marks) {
                    # set the width through Word's default: on this template a direct LineWidth
                    # above 0.5 pt is refused once the line exists
                    $w.Options.DefaultBorderLineWidth = $m[1]
                    $bd = $c.Borders.Item($m[0])
                    $bd.LineStyle = 1
                    if ($bd.LineWidth -ne $m[1]) { "  border width $($bd.LineWidth), wanted $($m[1])" }
                }
            }
            $t.Range.ParagraphFormat.Alignment = 1  # centred cells
            if ($t.Columns.Count -ge 7) { $t.Range.Font.Size = 8 } else { $t.Range.Font.Size = 9 }
        }
    }
    if ($abbr) {
        $abbr.Rows.LeftIndent = 4.6 * $cm
        $abbr.AutoFitBehavior(1)
        $abbr.Range.ParagraphFormat.Alignment = 0
    }

    # --- figures: embed and size to the full text block -------------------------------------
    $linked = 0
    foreach ($s in $d.InlineShapes) {
        if ($s.Range.Start -lt $body.Start) { continue }
        if ($s.LinkFormat) {
            $s.LinkFormat.SavePictureWithDocument = $true
            $s.LinkFormat.BreakLink()
        }
    }
    $full = ($d.PageSetup.PageWidth - $d.PageSetup.LeftMargin - $d.PageSetup.RightMargin)
    $maxH = 21 * $cm
    foreach ($s in $d.InlineShapes) {
        if ($s.Range.Start -lt $body.Start) { continue }
        if ($s.LinkFormat) { $linked++ }
        $ratio = $s.Height / $s.Width
        $wd = $full; if ($wd * $ratio -gt $maxH) { $wd = $maxH / $ratio }
        $s.LockAspectRatio = -1
        $s.Width = $wd
    }

    $d.Repaginate()
    $census.GetEnumerator() | Sort-Object Name | ForEach-Object { "  {0}: {1}" -f $_.Name, $_.Value }
    "figures {0} (still linked: {1}), tables {2}, references {3}" -f ($d.InlineShapes.Count), $linked, $d.Tables.Count, $refs.Paragraphs.Count
    "pages=" + $d.ComputeStatistics(2) + " words=" + $d.ComputeStatistics(0)
    $d.SaveAs2($Out, 16)
    $d.Close(0)
    "wrote $Out"
} finally { $w.Options.DefaultBorderLineWidth = $keepBorder; $w.Quit() }
