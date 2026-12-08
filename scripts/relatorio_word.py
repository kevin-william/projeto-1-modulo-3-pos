"""Diagrama relatórios acadêmicos editáveis e exporta o mesmo documento em PDF."""
import os
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


class TextoFormatado(HTMLParser):
    """Interpreta as quebras e os destaques do relatório de origem."""

    def __init__(self, paragrafo):
        super().__init__()
        self.paragrafo = paragrafo
        self.negrito = False

    def handle_starttag(self, tag, attrs):
        if tag == 'br':
            self.paragrafo.add_run().add_break()
        elif tag == 'b':
            self.negrito = True

    def handle_endtag(self, tag):
        if tag == 'b':
            self.negrito = False

    def handle_data(self, data):
        run = self.paragrafo.add_run(data)
        if self.negrito:
            run.bold = True


def elemento(nome, **atributos):
    no = OxmlElement(f'w:{nome}')
    for chave, valor in atributos.items():
        no.set(qn(f'w:{chave}'), str(valor))
    return no


class RelatorioWord:
    def __init__(self, autor, revisao, data, subtitulo):
        self.doc = Document()
        self.secoes = []
        self.doc.core_properties.author = autor
        self.doc.core_properties.title = f'Bulas em Contexto — revisão {revisao}'
        secao = self.doc.sections[0]
        secao.page_width, secao.page_height = Cm(21), Cm(29.7)
        secao.left_margin = secao.right_margin = Cm(2.4)
        secao.top_margin, secao.bottom_margin = Cm(2.2), Cm(2)
        secao.footer_distance = Cm(0.9)
        secao.different_first_page_header_footer = True
        normal = self.doc.styles['Normal']
        normal.font.name, normal.font.size = 'Arial', Pt(11)
        normal.font.color.rgb = RGBColor.from_string('223148')
        normal.paragraph_format.line_spacing = 1.18
        normal.paragraph_format.space_after = Pt(9)
        normal.paragraph_format.keep_together = True
        normal.element.get_or_add_rPr().append(elemento('lang', val='pt-BR'))

        for nome, tamanho, cor in [('Title', 31, '000000'), ('Subtitle', 15, '35465A'),
                                    ('Heading 1', 17, '173D63'), ('Heading 2', 12, '173D63')]:
            estilo = self.doc.styles[nome]
            estilo.font.name, estilo.font.size = 'Arial', Pt(tamanho)
            estilo.font.color.rgb = RGBColor.from_string(cor)
            estilo.font.bold = nome != 'Subtitle'
            estilo.font.italic = False
            estilo.paragraph_format.keep_with_next = True
            estilo.paragraph_format.space_before = Pt(15 if nome.startswith('Heading') else 0)
            estilo.paragraph_format.space_after = Pt(8)
            propriedades = estilo.element.get_or_add_pPr()
            borda = propriedades.find(qn('w:pBdr'))
            if borda is not None:
                propriedades.remove(borda)

        for nome, fonte, tamanho in [('Referência técnica', 'Arial', 9.5),
                                      ('Código técnico', 'Consolas', 9.5),
                                      ('Célula técnica', 'Arial', 10)]:
            estilo = self.doc.styles.add_style(nome, WD_STYLE_TYPE.PARAGRAPH)
            estilo.base_style = normal
            estilo.font.name, estilo.font.size = fonte, Pt(tamanho)
            estilo.paragraph_format.space_after = Pt(4)
        self.doc.styles['Código técnico'].element.get_or_add_pPr().append(elemento('shd', fill='EDF2F7'))

        rodape = secao.footer.paragraphs[0]
        rodape.style = normal
        rodape.paragraph_format.tab_stops.add_tab_stop(Cm(16.2), WD_TAB_ALIGNMENT.RIGHT)
        run = rodape.add_run(f'Bulas em Contexto  |  Revisão {revisao}\t')
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string('536477')
        rodape._p.append(elemento('fldSimple', instr='PAGE'))

        capa = self.doc.add_paragraph('Bulas em Contexto', 'Title')
        capa.paragraph_format.space_before = Pt(140)
        self.doc.add_paragraph(subtitulo, 'Subtitle')
        metadados = self.doc.add_paragraph(f'{autor}\nRevisão {revisao}\n{data}')
        metadados.paragraph_format.space_before = Pt(24)
        self.doc.add_page_break()
        self.sumario = self.doc.add_paragraph('Sumário', 'Heading 1')
        self.fim_sumario = self.doc.add_page_break()

    def texto(self, conteudo, estilo=None):
        self.doc.add_paragraph(str(conteudo), estilo)

    def texto_formatado(self, conteudo, estilo=None):
        paragrafo = self.doc.add_paragraph(style=estilo)
        TextoFormatado(paragrafo).feed(conteudo)

    def secao(self, titulo):
        paragrafo = self.doc.add_paragraph(titulo, 'Heading 1')
        indice = len(self.secoes) + 1
        destino = f'secao_{indice}'
        paragrafo._p.insert(1, elemento('bookmarkStart', id=indice, name=destino))
        paragrafo._p.append(elemento('bookmarkEnd', id=indice))
        self.secoes.append((titulo, destino))

    def subtitulo(self, titulo):
        self.doc.add_paragraph(titulo, 'Heading 2')

    def codigo(self, conteudo):
        self.texto(conteudo, 'Código técnico')

    def tabela(self, linhas, larguras=(0.36, 0.64)):
        tabela = self.doc.add_table(rows=0, cols=len(larguras))
        tabela.autofit = False
        for coluna, largura in zip(tabela.columns, larguras):
            coluna.width = Cm(16.2 * largura)
        bordas = elemento('tblBorders')
        bordas.append(elemento('insideH', val='single', sz=4, color='D5DFE8'))
        tabela._tbl.tblPr.append(bordas)
        for indice, valores in enumerate(linhas):
            if len(valores) != len(larguras):
                raise ValueError('Quantidade de células incompatível com a tabela.')
            linha = tabela.add_row()
            propriedades = linha._tr.get_or_add_trPr()
            propriedades.append(elemento('cantSplit'))
            if indice == 0:
                propriedades.append(elemento('tblHeader'))
            for celula, valor, largura in zip(linha.cells, valores, larguras):
                celula.width = Cm(16.2 * largura)
                paragrafo = celula.paragraphs[0]
                paragrafo.style = 'Célula técnica'
                paragrafo.paragraph_format.space_before = Pt(4)
                run = paragrafo.add_run(str(valor))
                run.bold = indice == 0
                paragrafo.paragraph_format.keep_with_next = indice in (0, len(linhas) - 2)
                if indice == 0:
                    celula._tc.get_or_add_tcPr().append(elemento('shd', fill='E5EEF6'))
        separador = self.doc.add_paragraph()
        separador.paragraph_format.space_after = Pt(0)
        separador.paragraph_format.line_spacing = Pt(5)

    def salvar(self, pdf):
        for titulo, destino in self.secoes:
            paragrafo = self.fim_sumario.insert_paragraph_before()
            link = elemento('hyperlink', anchor=destino)
            run = elemento('r')
            texto = elemento('t')
            texto.text = titulo
            run.append(texto)
            link.append(run)
            paragrafo._p.append(link)

        word = pdf.parent.parent / 'docx' / pdf.with_suffix('.docx').name
        temporarios = pdf.parents[2] / 'tmp'
        temporarios.mkdir(parents=True, exist_ok=True)
        soffice = Path(os.environ.get('LIBREOFFICE_EXECUTABLE') or
                       'C:/Program Files/LibreOffice/program/soffice.com')
        if not soffice.is_file():
            raise FileNotFoundError(f'Executável LibreOffice não encontrado: {soffice}')
        with TemporaryDirectory(prefix='relatorio-', dir=temporarios) as pasta:
            trabalho = Path(pasta).resolve()
            docx_temporario = trabalho / word.name
            pdf_temporario = trabalho / pdf.name
            self.doc.save(docx_temporario)
            subprocess.run([str(soffice), f'-env:UserInstallation={(trabalho / "perfil").as_uri()}',
                            '--headless', '--convert-to', 'pdf:writer_pdf_Export', '--outdir',
                            str(trabalho), str(docx_temporario)], check=True, timeout=90)
            if not pdf_temporario.is_file() or not pdf_temporario.stat().st_size:
                raise RuntimeError('O LibreOffice não produziu o PDF.')
            for origem, destino in [(docx_temporario, word), (pdf_temporario, pdf)]:
                destino.parent.mkdir(parents=True, exist_ok=True)
                origem.replace(destino)
        print(word)
        print(pdf)
