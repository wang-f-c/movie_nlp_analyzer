import sys
import requests
from bs4 import BeautifulSoup
import jieba
import jieba.analyse
import jieba.posseg as pseg
from collections import Counter
import pandas as pd
import re
import time
import random
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QTextEdit, QLineEdit,
                               QLabel, QProgressBar, QTabWidget, QTableWidget,
                               QTableWidgetItem, QHeaderView, QMessageBox, QComboBox,
                               QGroupBox)
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QFont, QPixmap, QPainter
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
import threading
from concurrent.futures import ThreadPoolExecutor


class NLPAnalyzer:
    """NLP分析器 - 核心NLP功能"""

    def __init__(self):
        self.setup_jieba()
        self.setup_sentiment_dict()

    def setup_jieba(self):
        """初始化jieba分词"""
        # 添加电影领域词汇
        movie_words = ['演技', '剧情', '特效', '导演', '演员', '镜头', '剪辑', '配乐',
                       '票房', '口碑', '烂片', '神作', '彩蛋', '续集', '前传']
        for word in movie_words:
            jieba.add_word(word)

    def setup_sentiment_dict(self):
        """构建情感词典"""
        self.positive_words = set([
            '好', '棒', '精彩', '优秀', '推荐', '喜欢', '感动', '出色', '完美', '精彩',
            '震撼', '感人', '值得', '不错', '喜欢', '爱', '赞', '精彩', '神作', '经典',
            '牛逼', '过瘾', '惊艳', '细腻', '深刻', '温暖', '欢乐', '刺激', '过瘾'
        ])
        self.negative_words = set([
            '差', '烂', '糟糕', '失望', '无聊', '难看', '垃圾', '浪费时间', '后悔', '讨厌',
            '恶心', '无语', '坑爹', '拙劣', '尴尬', '俗套', '拖沓', '混乱', '幼稚', '老套'
        ])

    def analyze_sentiment(self, text):
        """情感分析 - 使用多种方法"""
        # 方法1: 基于词典的情感分析
        lexicon_score = self.lexicon_based_analysis(text)

        # 方法2: 使用TextBlob进行情感分析
        try:
            blob = TextBlob(text)
            blob_score = blob.sentiment.polarity  # -1到1之间的分数
        except:
            blob_score = 0

        # 综合得分
        final_score = (lexicon_score + blob_score) / 2

        if final_score > 0.1:
            return "正面", final_score
        elif final_score < -0.1:
            return "负面", final_score
        else:
            return "中性", final_score

    def lexicon_based_analysis(self, text):
        """基于词典的情感分析"""
        words = jieba.lcut(text)
        positive_count = sum(1 for word in words if word in self.positive_words)
        negative_count = sum(1 for word in words if word in self.negative_words)

        total = positive_count + negative_count
        if total == 0:
            return 0
        return (positive_count - negative_count) / total

    def extract_keywords(self, texts, top_k=20):
        """提取关键词 - 使用TF-IDF和TextRank结合"""
        all_text = ' '.join(texts)

        # 方法1: TextRank算法
        textrank_keywords = jieba.analyse.textrank(all_text, topK=top_k, withWeight=True)

        # 方法2: TF-IDF算法
        tfidf_keywords = jieba.analyse.extract_tags(all_text, topK=top_k, withWeight=True)

        # 结合两种方法
        keyword_scores = {}
        for word, score in textrank_keywords:
            keyword_scores[word] = keyword_scores.get(word, 0) + score

        for word, score in tfidf_keywords:
            keyword_scores[word] = keyword_scores.get(word, 0) + score

        # 排序并返回前top_k个关键词
        sorted_keywords = sorted(keyword_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return sorted_keywords

    def aspect_analysis(self, comments):
        """方面情感分析 - 分析不同方面的评价"""
        aspects = {
            '演技': ['演技', '表演', '演员', '主演', '配角'],
            '剧情': ['剧情', '故事', '情节', '叙事', '剧本'],
            '特效': ['特效', '视觉效果', '画面', 'CG', '3D'],
            '导演': ['导演', '执导', '导演功力'],
            '音乐': ['音乐', '配乐', '音效', '插曲', '主题曲']
        }

        aspect_sentiments = {}

        for aspect, keywords in aspects.items():
            aspect_comments = []
            for comment in comments:
                if any(keyword in comment for keyword in keywords):
                    aspect_comments.append(comment)

            if aspect_comments:
                # 分析该方面的情感
                sentiments = [self.analyze_sentiment(comment)[1] for comment in aspect_comments]
                avg_sentiment = np.mean(sentiments)
                aspect_sentiments[aspect] = {
                    'count': len(aspect_comments),
                    'sentiment': avg_sentiment,
                    'comments': aspect_comments[:5]  # 取前5条相关评论
                }

        return aspect_sentiments

    def extract_entities(self, text):
        """命名实体识别 - 提取人名、地名等"""
        words = pseg.cut(text)
        entities = {
            '人物': [],
            '地点': [],
            '组织': []
        }

        for word, flag in words:
            if flag == 'nr':  # 人名
                entities['人物'].append(word)
            elif flag == 'ns':  # 地名
                entities['地点'].append(word)
            elif flag == 'nt':  # 机构名
                entities['组织'].append(word)

        return entities

    def calculate_similarity(self, comments):
        """计算评论相似度 - 发现热门话题"""
        if len(comments) < 2:
            return []

        # 使用TF-IDF向量化
        vectorizer = TfidfVectorizer(max_features=1000)
        tfidf_matrix = vectorizer.fit_transform(comments)

        # 计算余弦相似度
        similarity_matrix = cosine_similarity(tfidf_matrix)

        # 找到相似度高的评论对
        similar_pairs = []
        for i in range(len(comments)):
            for j in range(i + 1, len(comments)):
                if similarity_matrix[i][j] > 0.6:  # 相似度阈值
                    similar_pairs.append({
                        'comment1': comments[i][:50] + '...',
                        'comment2': comments[j][:50] + '...',
                        'similarity': similarity_matrix[i][j]
                    })

        return similar_pairs[:10]  # 返回前10个相似对


class DoubanCrawler(QThread):
    """豆瓣电影评论爬虫线程"""
    progress_updated = Signal(int)
    status_updated = Signal(str)
    data_ready = Signal(list)

    def __init__(self, movie_name, max_comments=50):
        super().__init__()
        self.movie_name = movie_name
        self.max_comments = max_comments
        self.comments = []
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        }

    def run(self):
        try:
            self.status_updated.emit("正在搜索电影...")
            movie_id = self.search_movie()
            if not movie_id:
                # search_movie 已经通过 status_updated.emit 发送了具体的错误信息
                return

            self.status_updated.emit(f"找到电影ID: {movie_id}，开始爬取评论...")
            self.crawl_comments(movie_id)
            self.status_updated.emit(f"爬取完成，共获取 {len(self.comments)} 条评论")
            self.data_ready.emit(self.comments)

        except Exception as e:
            self.status_updated.emit(f"爬取失败: {str(e)}")

    def search_movie(self):
        """搜索电影并返回电影ID"""
        search_url = "https://www.douban.com/search"
        params = {
            'q': self.movie_name,
            'cat': 1002
        }

        try:
            response = requests.get(search_url, params=params, headers=self.headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'html.parser')

            # 查找第一个搜索结果
            first_result = soup.find('a', class_='nbg')
            if first_result:
                redirect_link = first_result.get('href')
                # 从重定向链接中提取真实的电影详情页URL
                match_url_param = re.search(r'url=([^&]+)', redirect_link)
                if match_url_param:
                    encoded_movie_link = match_url_param.group(1)
                    import urllib.parse
                    movie_link = urllib.parse.unquote(encoded_movie_link)
                    match = re.search(r'subject/(\d+)', movie_link)
                    if match:
                        return match.group(1)
                    else:
                        print(f"解析ID失败的链接: {movie_link}")  # 添加打印语句
                        self.status_updated.emit(f"从电影详情页链接中解析ID失败: {movie_link}")
                        return None
                else:
                    self.status_updated.emit("无法从搜索结果链接中提取电影详情页URL")
                    return None
            else:
                self.status_updated.emit("未找到相关电影")
                return None

        except requests.exceptions.RequestException as e:
            self.status_updated.emit(f"HTTP请求失败: {e}")
            return None
        except Exception as e:
            self.status_updated.emit(f"搜索电影时发生未知错误: {e}")
            return None

    def crawl_comments(self, movie_id):
        """爬取电影评论"""
        start = 0
        session = requests.Session()
        session.headers.update(self.headers)

        while len(self.comments) < self.max_comments:
            comments_url = f"https://movie.douban.com/subject/{movie_id}/comments"
            params = {
                'start': start,
                'limit': 20,
                'status': 'P',
                'sort': 'new_score'
            }

            try:
                response = session.get(comments_url, params=params, timeout=10)
                response.raise_for_status()

                soup = BeautifulSoup(response.text, 'html.parser')

                comment_items = soup.find_all('div', class_='comment-item')
                if not comment_items:
                    break

                for item in comment_items:
                    if len(self.comments) >= self.max_comments:
                        break

                    comment_content = item.find('span', class_='short')
                    if comment_content:
                        comment_text = comment_content.get_text(strip=True)
                        if comment_text and len(comment_text) > 5:
                            self.comments.append(comment_text)

                progress = min(100, int(len(self.comments) / self.max_comments * 100))
                self.progress_updated.emit(progress)
                self.status_updated.emit(f"已获取 {len(self.comments)} 条评论...")

                next_link = soup.find('a', class_='next')
                if not next_link:
                    break

                start += 20
                time.sleep(1)  # 礼貌性延迟

            except Exception as e:
                print(f"爬取评论失败: {e}")
                break


class MplCanvas(FigureCanvas):
    """Matplotlib画布"""

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)


class MovieAnalysisApp(QMainWindow):
    """主应用界面"""
    nlp_analysis_finished = Signal(list, list, list, dict, list)  # 定义新信号

    def __init__(self):
        super().__init__()
        self.comments = []
        self.nlp_analyzer = NLPAnalyzer()
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("🎬 电影评论NLP分析系统")
        self.setGeometry(100, 100, 1200, 800)

        # 设置全局字体以支持中文显示
        font = QFont("Microsoft YaHei", 10)  # 尝试使用微软雅黑
        if not font.defaultFamily():  # 如果微软雅黑不可用，尝试黑体
            font = QFont("SimHei", 10)
        QApplication.setFont(font)

        # 设置应用样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f8f9fa;
            }
            QLabel {
                color: #2c3e50;
                padding: 5px;
                font-family: "Microsoft YaHei", "SimHei";
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 6px;
                font-weight: bold;
                font-family: "Microsoft YaHei", "SimHei";
                min-height: 25px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #1f618d;
            }
            QLineEdit, QComboBox {
                padding: 8px;
                border: 1px solid #dcdfe6;
                border-radius: 6px;
                background-color: white;
                font-family: "Microsoft YaHei", "SimHei";
                min-height: 25px;
            }
            QLineEdit:focus, QComboBox:focus {
                border: 1px solid #3498db;
            }
            QProgressBar {
                border: none;
                border-radius: 6px;
                text-align: center;
                background-color: #e9ecef;
                height: 20px;
            }
            QProgressBar::chunk {
                background-color: #2ecc71;
                border-radius: 6px;
            }
            QTabWidget::pane {
                border: 1px solid #e0e0e0;
                background-color: white;
                border-radius: 6px;
                top: -1px; 
            }
            QTabWidget::tab-bar {
                alignment: left;
            }
            QTabBar::tab {
                background-color: #f1f3f5;
                padding: 10px 20px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                color: #495057;
                font-family: "Microsoft YaHei", "SimHei";
            }
            QTabBar::tab:selected {
                background-color: white;
                border: 1px solid #e0e0e0;
                border-bottom: 1px solid white;
                color: #3498db;
                font-weight: bold;
            }
            QTabBar::tab:hover {
                background-color: #e9ecef;
            }
            QTextEdit {
                border: 1px solid #dcdfe6;
                border-radius: 6px;
                background-color: white;
                padding: 10px;
                font-family: "Microsoft YaHei", "SimHei";
            }
            QTableWidget {
                border: 1px solid #dcdfe6;
                border-radius: 6px;
                background-color: white;
                gridline-color: #f1f3f5;
                font-family: "Microsoft YaHei", "SimHei";
            }
            QTableWidget::item {
                padding: 8px;
                border-bottom: 1px solid #f1f3f5;
            }
            QTableWidget::item:selected {
                background-color: #e8f4fd;
                color: #2c3e50;
            }
            QHeaderView::section {
                background-color: #f8f9fa;
                padding: 10px;
                border: none;
                border-bottom: 2px solid #3498db;
                font-weight: bold;
                color: #2c3e50;
                font-family: "Microsoft YaHei", "SimHei";
            }
            QGroupBox {
                border: 1px solid #dcdfe6;
                border-radius: 6px;
                margin-top: 12px;
                font-family: "Microsoft YaHei", "SimHei";
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 5px;
                left: 10px;
                color: #3498db;
            }
        """)

        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)

        # 标题
        title = QLabel("🎬 电影评论NLP分析系统")
        title.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                padding: 15px;
                background-color: white;
                border-radius: 8px;
                border: 1px solid #e0e0e0;
            }
        """)
        layout.addWidget(title)

        # 搜索区域
        search_widget = QWidget()
        search_widget.setStyleSheet("""
            QWidget {
                background-color: white;
                border-radius: 8px;
                padding: 10px;
                border: 1px solid #e0e0e0;
            }
        """)
        search_layout = QHBoxLayout(search_widget)
        search_layout.setContentsMargins(10, 10, 10, 10)

        self.movie_input = QLineEdit()
        self.movie_input.setPlaceholderText("请输入电影名称...")
        self.movie_input.setText("流浪地球")
        self.movie_input.setMinimumHeight(35)
        self.movie_input.textChanged.connect(self.check_movie_input)

        self.input_hint_label = QLabel("")
        self.input_hint_label.setStyleSheet("color: #e74c3c; font-size: 11px;")
        search_layout.addWidget(self.input_hint_label)

        self.comment_count = QComboBox()
        self.comment_count.addItems(["30", "50", "100"])
        self.comment_count.setCurrentText("50")
        self.comment_count.setMinimumHeight(35)

        self.search_btn = QPushButton("🔍 开始分析")
        self.search_btn.setMinimumHeight(35)
        self.search_btn.setMinimumWidth(120)
        self.search_btn.clicked.connect(self.start_analysis)
        # 添加以下代码来设置按钮文字颜色和其他样式
        self.search_btn.setStyleSheet("""
            QPushButton {
                color: black;
                padding: 8px 16px;
                border-radius: 6px;
                font-weight: bold;
            }
        """)

        search_layout.addWidget(QLabel("电影名称:"))
        search_layout.addWidget(self.movie_input, 2)
        search_layout.addWidget(QLabel("评论数量:"))
        search_layout.addWidget(self.comment_count)
        search_layout.addWidget(self.search_btn)
        search_layout.addStretch()

        layout.addWidget(search_widget)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMinimumHeight(20)
        layout.addWidget(self.progress_bar)

        # 状态标签
        self.status_label = QLabel("准备就绪")
        self.status_label.setStyleSheet("""
            QLabel {
                background-color: #e8f5e9;
                padding: 10px;
                border-radius: 4px;
                border: 1px solid #c8e6c9;
                color: #2e7d32;
            }
        """)
        layout.addWidget(self.status_label)

        # 标签页
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # 创建各个标签页
        self.create_overview_tab()
        self.create_sentiment_tab()
        self.create_keyword_tab()
        self.create_aspect_tab()
        self.create_comments_tab()

    def create_overview_tab(self):
        """创建概览标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)

        self.overview_text = QTextEdit()
        self.overview_text.setReadOnly(True)
        self.overview_text.setStyleSheet("""
            QTextEdit {
                font-family: "Microsoft YaHei";
                font-size: 12px;
                line-height: 1.5;
            }
        """)
        layout.addWidget(self.overview_text)

        self.tabs.addTab(tab, "📊 分析概览")

    def create_sentiment_tab(self):
        """创建情感分析标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)

        # 情感分析图表
        sentiment_layout = QHBoxLayout()

        self.sentiment_canvas = MplCanvas(self, width=6, height=5)
        sentiment_layout.addWidget(self.sentiment_canvas)

        # 情感统计
        self.sentiment_stats = QTextEdit()
        self.sentiment_stats.setMaximumWidth(300)
        self.sentiment_stats.setReadOnly(True)
        self.sentiment_stats.setStyleSheet("""
            QTextEdit {
                font-family: "Microsoft YaHei";
                font-size: 11px;
                line-height: 1.4;
            }
        """)
        sentiment_layout.addWidget(self.sentiment_stats)

        layout.addLayout(sentiment_layout)
        self.tabs.addTab(tab, "😊 情感分析")

    def create_keyword_tab(self):
        """创建关键词分析标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)

        self.keyword_canvas = MplCanvas(self, width=8, height=6)
        layout.addWidget(self.keyword_canvas)

        self.tabs.addTab(tab, "🔑 关键词分析")

    def create_aspect_tab(self):
        """创建方面分析标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)

        self.aspect_canvas = MplCanvas(self, width=8, height=6)
        layout.addWidget(self.aspect_canvas)

        self.tabs.addTab(tab, "🎭 方面分析")



    def create_comments_tab(self):
        """创建评论详情标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)

        # 添加提示标签
        hint_label = QLabel("💡 双击评论行可查看完整内容")
        hint_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        layout.addWidget(hint_label)

        self.comments_table = QTableWidget()
        self.comments_table.setColumnCount(3)
        self.comments_table.setHorizontalHeaderLabels(["评论内容", "情感", "得分"])
        self.comments_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        
        # 设置表头字体
        header_font = QFont("Microsoft YaHei", 10, QFont.Bold)
        self.comments_table.horizontalHeader().setFont(header_font)
        
        # 设置表格字体以支持中文显示
        font = QFont("Microsoft YaHei", 9)
        self.comments_table.setFont(font)
        
        self.comments_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.comments_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.comments_table.cellDoubleClicked.connect(self.show_comment_detail)
        
        layout.addWidget(self.comments_table)

        self.tabs.addTab(tab, "💬 评论详情")

    def show_comment_detail(self, row, column):
        """显示评论详情"""
        comment = self.comments_table.item(row, 0).text()
        sentiment = self.comments_table.item(row, 1).text()
        score = self.comments_table.item(row, 2).text()
        
        detail_dialog = QMessageBox(self)
        detail_dialog.setWindowTitle("评论详情")
        detail_dialog.setText(f"<h3>评论内容</h3><p>{comment}</p><hr><b>情感:</b> {sentiment} | <b>得分:</b> {score}")
        detail_dialog.setStandardButtons(QMessageBox.Ok)
        
        # 设置对话框字体
        font = QFont("Microsoft YaHei", 10)
        detail_dialog.setFont(font)
        
        detail_dialog.exec()

    def start_analysis(self):
        """开始分析"""
        movie_name = self.movie_input.text().strip()
        if not movie_name:
            QMessageBox.warning(self, "警告", "请输入电影名称")
            return
        if len(movie_name) < 2:
            QMessageBox.warning(self, "警告", "电影名称太短，请输入至少两个字符")
            return
        if re.search(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', movie_name):
            QMessageBox.warning(self, "警告", "电影名称包含特殊字符，请检查")
            return

        self.progress_bar.setVisible(True)
        self.status_label.setText("开始分析...")
        self.status_label.setStyleSheet("""
            QLabel {
                background-color: #fff3cd;
                padding: 10px;
                border-radius: 4px;
                border: 1px solid #ffeaa7;
                color: #856404;
            }
        """)

        # 启动爬虫线程
        max_comments = int(self.comment_count.currentText())
        self.crawler = DoubanCrawler(movie_name, max_comments)
        self.crawler.progress_updated.connect(self.progress_bar.setValue)
        self.crawler.status_updated.connect(self.status_label.setText)
        self.crawler.data_ready.connect(self.on_data_ready)
        self.nlp_analysis_finished.connect(self.update_ui)  # 连接信号到UI更新槽
        self.crawler.start()

    def on_data_ready(self, comments):
        """数据准备完成后的处理"""
        self.comments = comments
        self.progress_bar.setVisible(False)

        # 执行NLP分析
        self.perform_nlp_analysis()

    def perform_nlp_analysis(self):
        """执行NLP分析"""
        self.status_label.setText("正在进行NLP分析...")

        # 在子线程中执行耗时的NLP分析
        analysis_thread = threading.Thread(target=self.run_nlp_analysis)
        analysis_thread.start()

    def run_nlp_analysis(self):
        """运行NLP分析"""
        try:
            # 1. 情感分析
            sentiments = []
            sentiment_scores = []
            for comment in self.comments:
                sentiment, score = self.nlp_analyzer.analyze_sentiment(comment)
                sentiments.append(sentiment)
                sentiment_scores.append(score)

            # 2. 关键词提取
            keywords = self.nlp_analyzer.extract_keywords(self.comments)

            # 3. 方面分析
            aspect_sentiments = self.nlp_analyzer.aspect_analysis(self.comments)

            # 4. 相似度分析（保留但不显示）
            similar_pairs = self.nlp_analyzer.calculate_similarity(self.comments)

            # 发射信号，将结果传递给主线程更新UI
            self.nlp_analysis_finished.emit(sentiments, sentiment_scores, keywords, aspect_sentiments, similar_pairs)

        except Exception as e:
            self.status_label.setText(f"分析失败: {str(e)}")

    def update_ui(self, sentiments, sentiment_scores, keywords, aspect_sentiments, similar_pairs):
        """更新UI显示分析结果"""
        # 更新概览
        self.update_overview(sentiments, keywords, aspect_sentiments)

        # 更新情感分析
        self.update_sentiment_analysis(sentiments, sentiment_scores)

        # 更新关键词分析
        self.update_keyword_analysis(keywords)

        # 更新方面分析
        self.update_aspect_analysis(aspect_sentiments)

        # 更新评论详情
        self.update_comments_detail(sentiments, sentiment_scores)

        self.status_label.setText("分析完成！")
        self.status_label.setStyleSheet("""
            QLabel {
                background-color: #d4edda;
                padding: 10px;
                border-radius: 4px;
                border: 1px solid #c3e6cb;
                color: #155724;
            }
        """)

    def check_movie_input(self):
        movie_name = self.movie_input.text().strip()
        if not movie_name:
            self.input_hint_label.setText("请输入电影名称")
            self.input_hint_label.setStyleSheet("color: gray;")
        elif len(movie_name) < 2:
            self.input_hint_label.setText("电影名称太短，请输入至少两个字符")
            self.input_hint_label.setStyleSheet("color: orange;")
        elif re.search(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', movie_name):
            self.input_hint_label.setText("电影名称包含特殊字符，请检查")
            self.input_hint_label.setStyleSheet("color: orange;")
        else:
            self.input_hint_label.setText("")

    def update_overview(self, sentiments, keywords, aspect_sentiments):
        """更新概览页面"""
        positive_count = sentiments.count("正面")
        negative_count = sentiments.count("负面")
        neutral_count = sentiments.count("中性")

        # 计算总体情感倾向
        if positive_count > negative_count and positive_count > neutral_count:
            overall_sentiment = "正面 👍"
        elif negative_count > positive_count and negative_count > neutral_count:
            overall_sentiment = "负面 👎"
        else:
            overall_sentiment = "中性 ⚖️"

        # 计算方面分析结果
        best_aspect = None
        worst_aspect = None
        max_score = -1
        min_score = 1

        for aspect, data in aspect_sentiments.items():
            score = data['sentiment']
            if score > max_score:
                max_score = score
                best_aspect = aspect
            if score < min_score:
                min_score = score
                worst_aspect = aspect

        overview_text = f"""
        <div style="font-family: 'Microsoft YaHei'; line-height: 1.6;">
        <h2 style="color: #2c3e50; text-align: center;">🎬 电影评论NLP分析报告</h2>

        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h3 style="color: #3498db;">📈 基本统计</h3>
        <table style="width: 100%; border-collapse: collapse;">
        <tr><td style="padding: 5px; border-bottom: 1px solid #eee;">总评论数</td><td style="padding: 5px; border-bottom: 1px solid #eee; text-align: right;"><b>{len(self.comments)} 条</b></td></tr>
        <tr><td style="padding: 5px; border-bottom: 1px solid #eee;">正面评论</td><td style="padding: 5px; border-bottom: 1px solid #eee; text-align: right; color: #27ae60;"><b>{positive_count} 条 ({positive_count / len(sentiments) * 100:.1f}%)</b></td></tr>
        <tr><td style="padding: 5px; border-bottom: 1px solid #eee;">负面评论</td><td style="padding: 5px; border-bottom: 1px solid #eee; text-align: right; color: #e74c3c;"><b>{negative_count} 条 ({negative_count / len(sentiments) * 100:.1f}%)</b></td></tr>
        <tr><td style="padding: 5px;">中性评论</td><td style="padding: 5px; text-align: right; color: #95a5a6;"><b>{neutral_count} 条 ({neutral_count / len(sentiments) * 100:.1f}%)</b></td></tr>
        </table>
        <p><b>总体情感倾向:</b> {overall_sentiment}</p>
        </div>

        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h3 style="color: #3498db;">🔑 核心关键词</h3>
        <p style="font-size: 14px;">{', '.join([f'<span style="background-color: #e3f2fd; padding: 3px 8px; border-radius: 12px; margin: 2px; display: inline-block;">{word}</span>' for word, score in keywords[:10]])}</p>
        </div>

        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h3 style="color: #3498db;">🎭 方面分析亮点</h3>
        <p><b>表现最佳方面:</b> {best_aspect if best_aspect else "无"} {f"(情感得分: {max_score:.3f})" if best_aspect else ""}</p>
        <p><b>需要改进方面:</b> {worst_aspect if worst_aspect else "无"} {f"(情感得分: {min_score:.3f})" if worst_aspect else ""}</p>
        </div>

        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h3 style="color: #3498db;">💡 NLP技术应用</h3>
        <ul>
        <li><b>情感分析:</b> 基于词典 + TextBlob的综合分析，实现多维度情感判断</li>
        <li><b>关键词提取:</b> TextRank + TF-IDF算法结合，提取最具代表性的词汇</li>
        <li><b>方面分析:</b> 针对演技、剧情、特效等方面的细粒度情感分析</li>
        <li><b>命名实体识别:</b> 使用jieba分词识别评论中的人物、地点、组织等实体</li>
        <li><b>数据可视化:</b> 通过图表直观展示分析结果，便于理解</li>
        </ul>
        </div>

        <div style="background-color: #e8f5e9; padding: 15px; border-radius: 8px; margin: 10px 0; border-left: 4px solid #4CAF50;">
        <h3 style="color: #2e7d32;">📊 分析结论</h3>
        <p>通过多维度分析，为电影制作方和观众提供了有价值的参考信息。</p>
        </div>
        </div>
        """

        self.overview_text.setHtml(overview_text)

    def update_sentiment_analysis(self, sentiments, scores):
        """更新情感分析页面"""
        # 清空图表
        self.sentiment_canvas.fig.clear()

        # 情感分布饼图
        ax1 = self.sentiment_canvas.fig.add_subplot(121)
        sentiment_counts = [sentiments.count("正面"), sentiments.count("负面"), sentiments.count("中性")]
        labels = ['正面', '负面', '中性']
        colors = ['#4CAF50', '#F44336', '#FFC107']
        ax1.pie(sentiment_counts, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('情感分布', fontsize=14, fontweight='bold')

        # 情感得分分布
        ax2 = self.sentiment_canvas.fig.add_subplot(122)
        ax2.hist(scores, bins=20, alpha=0.7, color='#2196F3', edgecolor='white')
        ax2.set_xlabel('情感得分')
        ax2.set_ylabel('评论数量')
        ax2.set_title('情感得分分布', fontsize=14, fontweight='bold')
        ax2.axvline(x=0, color='red', linestyle='--', alpha=0.8)
        ax2.grid(True, alpha=0.3)

        self.sentiment_canvas.fig.tight_layout()
        self.sentiment_canvas.draw()

        # 更新统计信息
        stats_text = f"""
        <div style="font-family: 'Microsoft YaHei'; line-height: 1.5;">
        <h3 style="color: #2c3e50;">📊 情感分析统计</h3>

        <table style="width: 100%; border-collapse: collapse;">
        <tr><td style="padding: 5px; border-bottom: 1px solid #eee;">平均情感得分</td><td style="padding: 5px; border-bottom: 1px solid #eee; text-align: right;"><b>{np.mean(scores):.3f}</b></td></tr>
        <tr><td style="padding: 5px; border-bottom: 1px solid #eee;">情感得分标准差</td><td style="padding: 5px; border-bottom: 1px solid #eee; text-align: right;"><b>{np.std(scores):.3f}</b></td></tr>
        <tr><td style="padding: 5px; border-bottom: 1px solid #eee;">正面评论数</td><td style="padding: 5px; border-bottom: 1px solid #eee; text-align: right; color: #27ae60;"><b>{sentiment_counts[0]} 条</b></td></tr>
        <tr><td style="padding: 5px; border-bottom: 1px solid #eee;">负面评论数</td><td style="padding: 5px; border-bottom: 1px solid #eee; text-align: right; color: #e74c3c;"><b>{sentiment_counts[1]} 条</b></td></tr>
        <tr><td style="padding: 5px;">中性评论数</td><td style="padding: 5px; text-align: right; color: #95a5a6;"><b>{sentiment_counts[2]} 条</b></td></tr>
        </table>

        <h4 style="color: #3498db; margin-top: 15px;">📈 分析方法</h4>
        <ul style="font-size: 11px;">
        <li><b>基于情感词典分析:</b> 使用自定义情感词典进行基础情感判断</li>
        <li><b>TextBlob情感分析:</b> 利用机器学习模型进行情感分析</li>
        <li><b>综合加权得分:</b> 结合两种方法得出最终情感得分</li>
        </ul>
        </div>
        """
        self.sentiment_stats.setHtml(stats_text)

    def update_keyword_analysis(self, keywords):
        """更新关键词分析页面"""
        self.keyword_canvas.fig.clear()
        ax = self.keyword_canvas.fig.add_subplot(111)

        words = [word for word, score in keywords[:15]]
        scores = [score for word, score in keywords[:15]]

        y_pos = np.arange(len(words))
        bars = ax.barh(y_pos, scores, color='#3498db', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words, fontsize=10)
        ax.set_xlabel('重要性得分', fontsize=12)
        ax.set_title('Top 15 关键词 (TextRank + TF-IDF)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        # 在条形图右侧显示数值
        for i, v in enumerate(scores):
            ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)

        self.keyword_canvas.fig.tight_layout()
        self.keyword_canvas.draw()

    def update_aspect_analysis(self, aspect_sentiments):
        """更新方面分析页面"""
        self.aspect_canvas.fig.clear()
        ax = self.aspect_canvas.fig.add_subplot(111)

        aspects = list(aspect_sentiments.keys())
        sentiments = [data['sentiment'] for data in aspect_sentiments.values()]
        counts = [data['count'] for data in aspect_sentiments.values()]

        # 创建双Y轴图表
        ax2 = ax.twinx()

        # 情感得分条形图
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57']
        bars = ax.bar(aspects, sentiments, color=colors, alpha=0.7)
        ax.set_ylabel('情感得分', fontsize=12)
        ax.set_ylim(-1, 1)
        ax.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        ax.grid(True, alpha=0.3, axis='y')

        # 评论数量折线图
        ax2.plot(aspects, counts, 'o-', color='#E74C3C', linewidth=2, markersize=8)
        ax2.set_ylabel('相关评论数量', fontsize=12)

        ax.set_title('方面情感分析', fontsize=14, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)

        # 在条形图上添加数值标签
        for i, v in enumerate(sentiments):
            ax.text(i, v + 0.05 if v >= 0 else v - 0.1, f'{v:.3f}',
                    ha='center', va='bottom' if v >= 0 else 'top', fontsize=10)

        self.aspect_canvas.fig.tight_layout()
        self.aspect_canvas.draw()

    def update_comments_detail(self, sentiments, scores):
        """更新评论详情页面"""
        self.comments_table.setRowCount(len(self.comments))

        for i, (comment, sentiment, score) in enumerate(zip(self.comments, sentiments, scores)):
            # 设置评论内容，确保中文字符正确显示
            comment_item = QTableWidgetItem(comment)
            comment_item.setFont(QFont("Microsoft YaHei", 9))

            # 设置情感列，根据情感类型设置颜色
            sentiment_item = QTableWidgetItem(sentiment)
            sentiment_item.setFont(QFont("Microsoft YaHei", 9))
            if sentiment == "正面":
                sentiment_item.setForeground(Qt.darkGreen)
            elif sentiment == "负面":
                sentiment_item.setForeground(Qt.darkRed)
            else:
                sentiment_item.setForeground(Qt.darkGray)

            # 设置得分列
            score_item = QTableWidgetItem(f"{score:.3f}")
            score_item.setFont(QFont("Microsoft YaHei", 9))
            if score > 0.1:
                score_item.setForeground(Qt.darkGreen)
            elif score < -0.1:
                score_item.setForeground(Qt.darkRed)
            else:
                score_item.setForeground(Qt.darkGray)

            self.comments_table.setItem(i, 0, comment_item)
            self.comments_table.setItem(i, 1, sentiment_item)
            self.comments_table.setItem(i, 2, score_item)


def main():
    app = QApplication(sys.argv)
    window = MovieAnalysisApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()