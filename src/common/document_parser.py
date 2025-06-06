'''
@author: mohy
@Date: 2024-12-24
'''

import platform
import logging
import docx
import os
os_type = platform.system()
if os_type == 'Windows':
    import win32com.client as win32
elif os_type == 'Linux':
    pass
else:
    logging.WARNING(f"不支持的操作系统:{os_type}，将无法处理doc后缀的文件")


import pdfplumber
from pdfplumber.utils import cluster_objects
from collections import Counter
import os
import fitz
from paddleocr import PaddleOCR
import re
from config.my_config_parser import MyConfigParser
my_config = MyConfigParser()


class DocumentLoader:
    def __init__(self, file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件路径不存在：【 {file_path} 】")
        self.file_path = file_path
        self.file_type = os.path.splitext(file_path)[1]

    def _doc2docx(self):
        """将doc文件转换为docx格式，返回转换后的文件路径"""
        docx_path = os.path.splitext(self.file_path)[0] + '.docx'  # 更安全的文件名处理
        if os_type == 'Windows':
            try:
                word = win32.Dispatch('Word.Application')
                word.Visible = False
                doc = word.Documents.Open(self.file_path)
                doc.SaveAs(docx_path, FileFormat=12)
                return docx_path  # 返回生成的文件路径
            except Exception as e:
                raise RuntimeError(f"DOC转DOCX失败: {str(e)}")
            finally:
                if 'doc' in locals() and doc.Close: doc.Close()
                if 'word' in locals(): word.Quit()
        elif os_type == 'Linux':
            # 添加超时和错误检查
            exit_code = os.system(f"libreoffice --headless --convert-to docx --outdir {os.path.dirname(docx_path)} {self.file_path} --infilter='Microsoft Word 2007-2013 XML'")
            if exit_code != 0:
                raise RuntimeError("DOC转DOCX失败，请检查libreoffice安装")
            return docx_path
        else:
            raise NotImplementedError(f"不支持的操作系统: {os_type}")

    def load_paragraphs(self):
        """加载文档段落，自动处理文件格式转换，返回段落列表"""
        try:
            if self.file_type == '.doc':
                docx_path = self._doc2docx()
                doc = docx.Document(docx_path)
                os.remove(docx_path)  # 读取后自动清理临时文件
            else:
                doc = docx.Document(self.file_path)
                
            return [para.text.strip() for para in doc.paragraphs if para.text.strip()]
        except Exception as e:
            logging.error(f"文档加载失败: {str(e)}")
            raise
    

class PDFLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.pdf = pdfplumber.open(self.file_path)
        self.total_pages = len(self.pdf.pages)

    def _remove_bold_duplicates(self, chars):
        '''
        读取加粗字体区域时会得到两个重复的字符，需要过滤重复
        '''
        seen = set()  # 用于存储已看到的元素的元组表示
        unique_chars = []  # 存储不重复的元素
        for char in chars:
            # 将字典中的值转换为元组以便于比较和存储在集合中
            char_tuple = (char['x0'], char['y0'], char['x1'], char['y1'], char['top'], char['bottom'], char['text'])
            if char_tuple not in seen:
                seen.add(char_tuple)
                unique_chars.append(char)
        return unique_chars

    def _extract_lines(self, page, y_tolerance=2):
        """提取并合并页面文本行，返回带坐标的文本行列表"""
        # 处理重复字符并聚类行
        chars = self._remove_bold_duplicates(page.chars)
        clustered_lines = cluster_objects(chars, "doctop", tolerance=y_tolerance)

        return [
            {
                "text": self._build_line_text(line_chars),
                "x0": line_chars[0]["x0"],
                "top": line_chars[0]["top"],
                "x1": line_chars[-1]["x1"],
                "bottom": line_chars[-1]["bottom"]
            }
            for line in clustered_lines
            if (line_chars := self._clean_line_chars(line))  # 清理空字符并排序
        ]

    def _build_line_text(self, chars):
        """构建合并后的文本行"""
        return "".join(c["text"] for c in chars).strip()

    def _clean_line_chars(self, line):
        """清理行首尾空字符并排序"""
        # 过滤空字符并排序
        filtered = [c for c in line if c.get('text', '').strip()]
        return sorted(filtered, key=lambda x: x["x0"])

    def _is_in_table(self, table_areas, x0, top, x1, bottom):
        return any(
            (area[0] <= x0 <= area[2] and
             area[1] <= top <= area[3] and
             area[0] <= x1 <= area[2] and
             area[1] <= bottom <= area[3])
            for area in table_areas
        )

    def _contains_chinese_characters(self, s):
        # 仅匹配汉字字符
        han_pattern = re.compile(r'[\u4e00-\u9fa5]')
        return bool(han_pattern.search(s))

    def _filter_exclusion_line(self, page, lines, page_num):
        """过滤政府网页PDF的页眉页脚和表格内容"""
        from enum import Enum
        class PageType(Enum):
            GOV_HOME = 0
            GOV_OTHER = 1
            NORMAL = 2
        
        Y_RANGE = (26, 765)  # 常规页面Y轴范围
        GOV_Y_RANGE = (50, 826)  # 政府页面Y轴范围

        # 判断页面类型
        page_type = PageType.GOV_HOME if page_num == 0 else PageType.NORMAL
        if any('://www.' in line['text'] for line in lines[-2:]):
            page_type = PageType.GOV_HOME if page_num == 0 else PageType.GOV_OTHER

        # 过滤非中文字符的页脚
        lines = self._filter_non_chinese_footer(lines)

        # 表格内容过滤
        if page_type == PageType.NORMAL and page_num > 0:
            lines = self._filter_table_content(page, lines)

        # Y轴范围过滤
        y_min, y_max = GOV_Y_RANGE if page_type != PageType.NORMAL else Y_RANGE
        filtered_lines = [line for line in lines if y_min < line['bottom'] < y_max]

        # 政府网页特殊处理
        if page_type != PageType.NORMAL:
            filtered_lines = self._filter_gov_content(filtered_lines, page_num)

        return filtered_lines, False

    def _filter_non_chinese_footer(self, lines):
        """过滤非中文的页脚行"""
        return [line for line in lines if self._contains_chinese_characters(line['text'])][:-2]

    def _filter_table_content(self, page, lines):
        """过滤表格中的文本"""
        table_areas = [table.bbox for table in page.find_tables()]
        return [
            line for line in lines 
            if not self._is_in_table(
                table_areas,
                line['x0'],
                line['top'],
                line['x1'],
                line['bottom']
            )
        ]

    def _filter_gov_content(self, lines, page_num):
        """过滤政府网页特定内容"""
        GOV_HEADER_MARKS = {'当前位置：', '首页', '您的位置', '网站首页', '所在位置'}
        GOV_FOOTER_MARKS = {'Copyright ©', '版权所有：', '扫一扫在手机打开当前页', '【相关链接】'}
        # 页眉过滤（反向查找第一个匹配项）
        if header_pos := next((i for i, line in enumerate(reversed(lines)) 
                             if line['text'].startswith(tuple(GOV_HEADER_MARKS))), None):
            lines = lines[-header_pos+1:]

        # 页脚过滤（正向查找第一个匹配项）
        if footer_pos := next((i for i, line in enumerate(lines) 
                             if line['text'].startswith(tuple(GOV_FOOTER_MARKS))), None):
            lines = lines[:footer_pos]
            if page_num == self.total_pages - 2:
                return lines, True

        return lines

    def _ends_with_english_char(self, s):
        # 使用正则表达式检查字符串是否以英文字母结尾
        return bool(re.search(r'[a-zA-Z]$', s))


    def _merge_paragraphs(self, lines):
        '''
        将行合并成段落
        '''
        if not lines:
            return []

        # 数据结构校验
        if isinstance(lines[0], str):
            return lines  # OCR结果直接返回

        # 过滤混合数据结构中的异常项
        valid_lines = [line for line in lines if isinstance(line, dict) and 'x0' in line]
        
        # 根据当前行的x0坐标判断是否与前一行合并
        x0_list = [line['x0'] for line in valid_lines]
        x0_dict = dict(sorted(Counter(x0_list).items(), key=lambda x:x[1], reverse=True))
        
        para_start_x0 = max(list(x0_dict.keys())[:2])
        para_mid_x0 = min(list(x0_dict.keys())[:2])
        # print(f"段落开始的x0：【{para_start_x0}】, 段落未结束的x0：【{para_mid_x0}】")
        # 依次遍历line， 如果line的x0等于段落未结束的x0，则把当前行与前一行合并，否则将line添加到paragraphs中
        paragraphs = []
        for line in valid_lines:
            if para_mid_x0-2 <= line['x0'] <= para_mid_x0+2 and not '附件' in line['text'] and paragraphs != []:  # 附件应该单独一行
                if self._ends_with_english_char(paragraphs[-1]):  # 如果前一行以英文字符结尾，则添加空格
                    paragraphs[-1] += ' ' + line['text']
                else:
                    paragraphs[-1] += line['text']
            else:
                paragraphs.append(line['text'])
        return paragraphs
    

    def _page2img(self, page_num):
        # 打开pdf文件，逐页转换
        pdf_file = fitz.open(self.file_path)
        page = pdf_file[page_num]
        rotate = int(0)
        # 每个尺寸的缩放系数为1.3，这将为我们生成分辨率提高2.6的图像。
        # 此处若是不做设置，默认图片大小为：792X612, dpi=96
        zoom_x = 1.33333333  # (1.33333333-->1056x816)   (2-->1584x1224)
        zoom_y = 1.33333333
        mat = fitz.Matrix(zoom_x, zoom_y).prerotate(rotate)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        save_dir = self.file_path.replace('.pdf', '')
        os.makedirs(save_dir, exist_ok=True)
        img_path = os.path.join(save_dir, f'images_{page_num}.png')
        pix.save(img_path)  # 将图片写入指定的文件夹内
        print(f"图片保存在【{save_dir}】")
        return img_path

    def _ocr_scan(self, page_num):
        img_path = self._page2img(page_num)        
        inference_dir = my_config.get_ocr_model_path()
        ocr = PaddleOCR(use_angle_cls=True, lang="ch", det_model_dir=os.path.join(inference_dir, 'det'),rec_model_dir=os.path.join(inference_dir, 'rec'),cls_model_dir=os.path.join(inference_dir, 'cls'))
        # ocr = PaddleOCR(use_angle_cls=True, lang="ch")
        result = ocr.ocr(img_path, cls=True)
        lines = []
        lines = [
            {
                'text': text_tuple[0],
                'x0': pos[0][0],
                'top': pos[0][1],
                'x1': pos[1][0],
                'bottom': pos[2][1]
            }
            for line in result if line is not None
            for pos, text_tuple in line
        ] if result else []
        return lines


    def load_paragraphs(self):
        all_lines = []  # 存储所有页的行
        # 判断页面类型，页面类型分为：（1）NMPA、CDE这类政府网页（2）一般文件（3）人民网www.npc.gov.cn、www.gov.cn
        # 全国人大页面较乱，跳过
        first_page_text = ''.join([line['text'] for line in self._extract_lines(self.pdf.pages[0])])
        if 'www.npc.gov.cn' in first_page_text:  # 全国人大网页
            self.pdf.close()
            return []
        for page_num, page in enumerate(self.pdf.pages):
            # 提取行
            lines = self._extract_lines(page)
            # for line in lines:
            #     print(f"文本: 【{line['text']}】, x0：【{line['x0']}】，bottom：【{line['bottom']}】")
            if len(lines) == 0:  # 该页无内容，很有可能是扫描页，需要ocr识别
                lines = self._ocr_scan(page_num)
            if lines == []: # ocr识别后仍然无内容，可能为空页面，跳过
                print(f"第{page_num}页无内容，跳过")
                continue
            
            # 过滤掉脏信息
            lines, is_stop = self._filter_exclusion_line(page, lines, page_num)
            all_lines += lines
            if is_stop:  # 遇到结束读取的信号，直接结束循环
                break
        self.pdf.close()
        # 合并段落
        paragraphs = self._merge_paragraphs(all_lines)
        return paragraphs



if __name__ == '__main__':
    # 读取doc格式的文件
    path = os.path.join(my_config.get_root_dir(), "data/source_files/通用法/《中华人民共和国疫苗管理法》（主席令第30号）.doc")
    doc_loader = DocumentLoader(path)
    paras = doc_loader.load_paragraphs()
    with open(path.replace(os.path.splitext(path)[1], '.txt'), 'w', encoding='utf-8') as f:
        f.writelines('\n'.join(paras))
        
    # 读取docx格式文件
    path = os.path.join(my_config.get_root_dir(), "data/source_files/药品注册/总局关于发布人表皮生长因子受体（EGFR）突变基因检测试剂等4项注册技术审查指导原则的通告（2018年第36号）-附件1.docx")
    doc_loader = DocumentLoader(path)
    paras = doc_loader.load_paragraphs()
    with open(path.replace(os.path.splitext(path)[1], '.txt'), 'w', encoding='utf-8') as f:
        f.writelines('\n'.join(paras))


    # 读取pdf格式文件
    path = os.path.join(my_config.get_root_dir(), "data/source_files/临床试验/《急性淋巴细胞白血病药物临床试验中检测微小残留病的技术指导原则》.pdf")
    pdf_loader = PDFLoader(path)
    paras = pdf_loader.load_paragraphs()
    with open(path.replace(os.path.splitext(path)[1], '.txt'), 'w', encoding='utf-8') as f:
        f.writelines('\n'.join(paras))


