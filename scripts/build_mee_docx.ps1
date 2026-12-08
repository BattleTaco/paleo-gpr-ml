# Turn paper B's HTML parts into MEE-ready .docx files. Called by scripts/build_mee_docx.py with
# -Jobs "html|docx|lines;html|docx|lines". Word runs hidden with macros disabled. Each file gets
# A4 with 2.5 cm margins, Times New Roman 12 pt double spaced, page numbers, continuous line
# numbers where asked, tables fitted to the page, and figures embedded at text width.
param([string]$Jobs)
$ErrorActionPreference = "Stop"
$cm = 28.3465

$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.AutomationSecurity = 3  # force-disable macros
$w.Options.CheckSpellingAsYouType = $false
$w.Options.CheckGrammarAsYouType = $false
try {
    foreach ($job in $Jobs.Split(";")) {
        # optional fourth field (paper A's JAG build): "single" for single spacing, "pdf" to also
        # save a PDF next to the .docx, or both as "single+pdf"
        $html, $out, $lines, $style = $job.Split("|")
        if (-not $style) { $style = "" }
        # "pe" (paper B for Palaeontologia Electronica): bold headings, first-order ones centred,
        # first lines of body paragraphs indented
        $pe = ($style -split "\+") -contains "pe"
        $src = $w.Documents.Open($html, $false, $true)
        $d = $w.Documents.Add()
        $d.Content.FormattedText = $src.Content.FormattedText
        $src.Close(0)

        $ps = $d.PageSetup
        $ps.PaperSize = 7  # A4
        $ps.TopMargin = 2.5 * $cm; $ps.BottomMargin = 2.5 * $cm
        $ps.LeftMargin = 2.5 * $cm; $ps.RightMargin = 2.5 * $cm
        if ($lines -eq "1") {
            $ps.LineNumbering.Active = $true
            $ps.LineNumbering.RestartMode = 2  # continuous
            $ps.LineNumbering.CountBy = 1
        }
        $d.Sections(1).Footers(1).PageNumbers.Add(1, $true) | Out-Null  # centred, from page 1

        # body text: one font, double spaced; headings keep their weight, in the same font
        $d.Content.Font.Name = "Times New Roman"
        foreach ($p in $d.Paragraphs) {
            $inTable = $p.Range.Information(12)
            $f = $p.Format
            if ($inTable) {
                $f.LineSpacingRule = 0  # single inside tables
                $f.SpaceBefore = 0; $f.SpaceAfter = 0
                $p.Range.Font.Size = 9
            } else {
                if ($out -like "*cover_letter*" -or $style -like "*single*") { $f.LineSpacingRule = 0 }
                else { $f.LineSpacingRule = 2 }  # double
                $f.SpaceBefore = 0; $f.SpaceAfter = 6
                $lvl = $p.OutlineLevel
                if ($lvl -lt 10) { $p.Range.Font.Color = -16777216 }  # headings black, not Word's blue
                if ($lvl -lt 10 -and ($out -like "*paper_a_*" -or $pe)) { $p.Range.Font.Bold = $true }
                if ($pe -and $lvl -le 2) { $f.Alignment = 1 }  # title and first-order centred
                if ($pe -and $p.Range.Text -like "Table *") { $f.KeepWithNext = $true }
                if ($pe -and $lvl -eq 10 -and $p.Range.ListFormat.ListType -eq 0 -and `
                        $p.Range.InlineShapes.Count -eq 0) { $f.FirstLineIndent = 1.27 * $cm }
                if ($lvl -eq 1) { $p.Range.Font.Size = 14 }
                elseif ($lvl -eq 2) { $p.Range.Font.Size = 13 }
                else { $p.Range.Font.Size = 12 }
            }
        }

        foreach ($t in $d.Tables) {
            $t.Rows.LeftIndent = 0
            $t.AutoFitBehavior(2)  # fit to the page width
            $t.Borders.Enable = $true
            $t.Rows(1).Range.Font.Bold = $true
            $t.Rows(1).HeadingFormat = $true  # repeat the header row across pages
        }

        $linked = 0
        foreach ($s in $d.InlineShapes) {
            if ($s.LinkFormat) {
                $s.LinkFormat.SavePictureWithDocument = $true
                $s.LinkFormat.BreakLink()
            }
        }
        $full = $ps.PageWidth - $ps.LeftMargin - $ps.RightMargin
        foreach ($s in $d.InlineShapes) {
            if ($s.LinkFormat) { $linked++ }
            $s.LockAspectRatio = -1
            $ratio = $s.Height / $s.Width
            $wd = $full; if ($wd * $ratio -gt 20 * $cm) { $wd = 20 * $cm / $ratio }
            $s.Width = $wd
            $s.Range.ParagraphFormat.LineSpacingRule = 0  # a double-spaced line would clip it
            $s.Range.ParagraphFormat.Alignment = 1
        }

        $d.Repaginate()
        "{0}: pages {1}, words {2}, figures {3} (still linked {4}), tables {5}, line numbers {6}" -f `
            (Split-Path $out -Leaf), $d.ComputeStatistics(2), $d.ComputeStatistics(0), `
            $d.InlineShapes.Count, $linked, $d.Tables.Count, ($lines -eq "1")
        if ($out -notlike "*title_page*" -and $out -notlike "*cover_letter*") {
            # files reviewers see: drop author, last-modified-by and other document properties
            $d.RemoveDocumentInformation(99)  # wdRDIAll
        }
        $d.SaveAs2($out, 16)
        if ($style -like "*pdf*") { $d.SaveAs2([IO.Path]::ChangeExtension($out, ".pdf"), 17) }
        $d.Close(0)
    }
} finally { $w.Quit() }
