from runbook_qa.chunk import chunk_markdown


def test_heading_stays_on_the_chunk():
    text = "# First checks\n\nLook at the health URL.\n"
    chunks = chunk_markdown(text, "outage.md", window=80, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].section == "First checks"
    assert chunks[0].doc == "outage.md"
    assert chunks[0].text.startswith("# First checks")


def test_long_section_overlap_is_still_labelled():
    body = ("step " * 80).strip()
    text = f"# Deploy\n\n{body}\n"
    chunks = chunk_markdown(text, "deploy.md", window=80, overlap=20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.section == "Deploy"
        assert chunk.text.startswith("# Deploy")
    # The overlap is part of the next labelled window, not a stray chunk.
    assert all(chunk.section for chunk in chunks)


def test_preface_without_a_heading_uses_the_file_stem():
    chunks = chunk_markdown("just a note\n", "disk.md")
    assert len(chunks) == 1
    assert chunks[0].section == "disk"


def test_two_headings_do_not_bleed():
    text = "# One\n\nalpha\n\n# Two\n\nbeta\n"
    chunks = chunk_markdown(text, "notes.md", window=200, overlap=20)
    assert [c.section for c in chunks] == ["One", "Two"]
    assert "beta" not in chunks[0].text
    assert "alpha" not in chunks[1].text


def test_crlf_headings_still_split():
    text = "# One\r\n\r\nalpha\r\n\r\n# Two\r\n\r\nbeta\r\n"
    chunks = chunk_markdown(text, "notes.md")
    assert [c.section for c in chunks] == ["One", "Two"]
