"""
Agent管理器 - 核心管理agent
负责管理所有功能性agent，处理agent之间的协调和通信
"""
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

# 导入功能性agent
from metdata_agent import asset_understanding, data_recommender
from query_agent.intent_parser import IntentParser, ParsedIntent, QueryIntent, QueryType
from query_agent.code_generator import CodeGenerator
from text2sql_module import text2sql_processor
from utils.database import db_manager
from utils.error_handler import ErrorHandler, safe_execute

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ConversationContext:
    """对话上下文"""
    session_id: str
    user_id: Optional[str] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    current_intent: Optional[str] = None
    metadata_cache: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

class AgentManager:
    """Agent管理器 - 核心管理类"""
    
    def __init__(self):
        """初始化agent管理器"""
        self.agents = {
            'metadata': {
                'understanding': asset_understanding,
                'recommender': data_recommender
            },
            'query': {
                'intent_parser': IntentParser(),
                'code_generator': CodeGenerator()
            },
            'text2sql': {
                'processor': text2sql_processor
            }
        }
        
        self.contexts: Dict[str, ConversationContext] = {}
        #状态跟踪 ：记录当前正在使用的会话ID，用于系统内部状态管理
        self.current_session: Optional[str] = None
        
        logger.info("Agent管理器初始化完成（已集成Text2SQL）")
    
    def create_session(self, session_id: str, user_id: Optional[str] = None) -> str:
        """创建新的对话会话"""
        if session_id not in self.contexts:
            self.contexts[session_id] = ConversationContext(
                session_id=session_id,
                user_id=user_id
            )
            logger.info(f"创建新会话: {session_id}")
        
        self.current_session = session_id
        return session_id
    
    def get_context(self, session_id: str) -> Optional[ConversationContext]:
        """获取对话上下文"""
        return self.contexts.get(session_id)
    
    def update_context(self, session_id: str, **kwargs):
        """更新对话上下文"""
        if session_id in self.contexts:
            context = self.contexts[session_id]
            for key, value in kwargs.items():
                if hasattr(context, key):
                    setattr(context, key, value)
            context.updated_at = datetime.now()
    
    def add_to_history(self, session_id: str, role: str, content: str, metadata: Optional[Dict] = None):
        """添加对话历史"""
        if session_id in self.contexts:
            self.contexts[session_id].history.append({
                'role': role,
                'content': content,
                'metadata': metadata or {},
                'timestamp': datetime.now().isoformat()
            })
    
    def process_query(self, query: str, session_id: str = 'default') -> Dict[str, Any]:
        """处理用户查询的主要入口"""
        return safe_execute(
            lambda: self._process_query_internal(query, session_id),
            "查询处理",
            session_id
        )
    
    def _process_query_internal(self, query: str, session_id: str) -> Dict[str, Any]:
        """内部查询处理逻辑"""
        # 确保会话存在
        if session_id not in self.contexts:
            self.create_session(session_id)
        
        context = self.get_context(session_id)
        
        # 记录用户查询
        self.add_to_history(session_id, 'user', query)
        
        ErrorHandler.log_info(f"处理查询: {query}", "process_query", session_id)
        
        # 第一步：使用query_agent解析意图
        intent_result = self._parse_intent(query, session_id)
        if not intent_result['success']:
            return intent_result
        
        intent = intent_result['intent']
        entities = intent_result['entities']
        
        # 更新上下文
        self.update_context(session_id, current_intent=intent.value)
        
        # 第二步：根据意图选择处理策略
        intent_handlers = {
            'data_retrieval': self._handle_data_query_with_text2sql,
            'metadata_query': self._handle_metadata_query,
            'table_info': self._handle_table_info,
            'schema_query': self._handle_schema_query,
            'data_validation': self._handle_conversation_query,
            'data_count': self._handle_data_query_with_text2sql
        }
        
        handler = intent_handlers.get(intent.value, self._handle_general_query)
        return handler(query, entities, session_id)
    
    def _parse_intent(self, query: str, session_id: str) -> Dict[str, Any]:
        """解析查询意图"""
        try:
            # 使用query_agent的意图解析器
            intent_parser_instance = self.agents['query']['intent_parser']
            result = intent_parser_instance.parse_intent(query)
            
            # 检查返回结果格式
            if isinstance(result, ParsedIntent):
                logger.info(f"解析意图成功: {result.intent.value}")
                return {
                    'success': True,
                    'intent': result.intent,
                    'entities': {
                        'parsed_intent': result,
                        'entities': result.entities,
                        'attributes': result.attributes,
                        'conditions': result.conditions,
                        'aggregations': result.aggregations,
                        'order_by': result.order_by,
                        'limit': result.limit
                    },
                    'parsed_intent': result
                }
            elif isinstance(result, dict) and result.get('success'):
                logger.info(f"解析意图成功: {result.get('intent', 'unknown')}")
                return result
            else:
                logger.warning(f"意图解析失败: {result.get('error', '未知错误')}")
                return result
            
        except Exception as e:
            logger.error(f"意图解析异常: {e}")
            return {
                'success': False,
                'error': f'意图解析失败: {str(e)}'
            }
    
    def _handle_data_query_with_text2sql(self, query: str, entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        """使用Text2SQL处理数据查询"""
        try:
            logger.info(f"使用Text2SQL处理数据查询: {query}")
            
            # 使用Text2SQL处理器处理查询
            text2sql_instance = self.agents['text2sql']['processor']
            result = text2sql_instance.process_query(query, session_id)
            
            if result['success']:
                # 记录助手回复
                self.add_to_history(session_id, 'assistant', 
                                  result['explanation'],
                                  {'sql': result['sql_query'], 'result_count': result['row_count']})
                
                # 添加agent信息
                result['agent'] = 'text2sql'
                result['intent'] = 'data_retrieval'
                
                logger.info(f"Text2SQL查询成功，返回{result['row_count']}行结果")
            else:
                logger.error(f"Text2SQL查询失败: {result['error']}")
            
            return result
            
        except Exception as e:
            logger.error(f"Text2SQL处理错误: {e}")
            return {
                'success': False,
                'error': f'Text2SQL处理失败: {str(e)}',
                'session_id': session_id,
                'agent': 'text2sql'
            }
    

    def _handle_metadata_query(self, query: str, entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        """处理元数据查询"""
        try:
            # 使用元数据智能体处理
            if 'tables' in entities:
                # 分析特定表
                table_names = entities['tables']
                results = []
                
                for table_name in table_names:
                    result = asset_understanding.analyze_table_structure(table_name)
                    if result['success']:
                        results.append(result)
                
                response = {
                    'success': True,
                    'intent': 'metadata_query',
                    'type': 'table_analysis',
                    'results': results,
                    'session_id': session_id
                }
                
            else:
                # 获取数据推荐
                result = data_recommender.recommend_tables(query)
                response = {
                    'success': True,
                    'intent': 'metadata_query',
                    'type': 'recommendations',
                    'recommendations': result,
                    'session_id': session_id
                }
            
            # 记录助手回复
            self.add_to_history(session_id, 'assistant', 
                              f"已处理元数据查询，返回{len(response.get('results', response.get('recommendations', [])))}个结果")
            
            return response
            
        except Exception as e:
            logger.error(f"元数据查询处理错误: {e}")
            return {
                'success': False,
                'error': f'元数据查询处理失败: {str(e)}',
                'session_id': session_id
            }
    
    def _handle_table_info(self, query: str, entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        """处理表信息查询"""
        try:
            if 'tables' not in entities:
                return {
                    'success': False,
                    'error': '未指定要查询的表名',
                    'session_id': session_id
                }
            
            table_name = entities['tables'][0]  # 取第一个表名
            result = asset_understanding.analyze_table_structure(table_name)
            
            if result['success']:
                # 获取字段语义分析
                field_analysis = asset_understanding.analyze_field_semantics(table_name)
                result['field_semantics'] = field_analysis.get('fields', [])
            
            # 记录助手回复
            self.add_to_history(session_id, 'assistant', 
                              f"已获取表 {table_name} 的详细信息")
            
            result['session_id'] = session_id
            return result
            
        except Exception as e:
            logger.error(f"表信息查询处理错误: {e}")
            return {
                'success': False,
                'error': f'表信息查询处理失败: {str(e)}',
                'session_id': session_id
            }
    
    def _handle_schema_query(self, query: str, entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        """处理模式查询"""
        try:
            # 获取所有表信息
            tables = db_manager.get_all_tables()
            
            # 获取推荐表
            recommendations = data_recommender.recommend_tables(query)
            
            response = {
                'success': True,
                'intent': 'schema_query',
                'tables': tables,
                'recommendations': recommendations,
                'session_id': session_id
            }
            
            # 记录助手回复
            self.add_to_history(session_id, 'assistant', 
                              f"已获取数据库模式信息，共{len(tables)}个表")
            
            return response
            
        except Exception as e:
            logger.error(f"模式查询处理错误: {e}")
            return {
                'success': False,
                'error': f'模式查询处理失败: {str(e)}',
                'session_id': session_id
            }
    
    def _handle_conversation_query(self, query: str, entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        """处理对话查询"""
        try:
            # 简单的对话响应逻辑
            query_lower = query.lower()
            
            if '你是谁' in query_lower or '你是什么' in query_lower:
                response_text = "我是多智能体数据查询系统，可以帮助您：\n• 自然语言查询数据库\n• 生成SQL代码\n• 分析数据结构\n• 提供查询建议"
            elif '你能做什么' in query_lower or '功能' in query_lower:
                response_text = "我可以帮您：\n• 使用自然语言查询数据库数据\n• 生成和执行SQL语句\n• 分析数据库表结构\n• 提供数据查询建议\n• 支持多种查询类型（检索、分析、统计等）"
            elif '怎么用' in query_lower or '如何使用' in query_lower:
                response_text = "使用方法：\n1. 直接输入自然语言查询，如'显示所有用户信息'\n2. 使用'sql <查询>'命令进行Text2SQL查询\n3. 使用'tables'命令查看所有表\n4. 使用'table <表名>'查看表结构\n5. 输入'help'查看更多帮助"
            elif '帮助' in query_lower or 'help' in query_lower:
                response_text = "帮助信息：\n• 自然语言查询：直接输入问题\n• SQL查询：sql <查询内容>\n• 查看表列表：tables\n• 查看表结构：table <表名>\n• 查看状态：status\n• 查看历史：history\n• 清除历史：clear\n• 退出：quit/exit"
            else:
                response_text = "我理解您的问题，但我主要专注于数据查询相关任务。您可以：\n• 询问数据库相关的问题\n• 请求生成SQL查询\n• 查看表结构和数据\n• 输入'help'查看更多功能"
            
            response = {
                'success': True,
                'intent': 'conversation',
                'message': response_text,
                'suggestions': [
                    '查询所有表的信息',
                    '获取特定表的结构',
                    '执行数据查询',
                    '分析字段含义'
                ],
                'session_id': session_id
            }
            
            # 记录助手回复
            self.add_to_history(session_id, 'assistant', response_text)
            
            return response
            
        except Exception as e:
            logger.error(f"对话查询处理错误: {e}")
            return {
                'success': False,
                'error': f'对话查询处理失败: {str(e)}',
                'session_id': session_id
            }
    
    def _handle_general_query(self, query: str, entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        """处理通用查询"""
        try:
            # 尝试提供查询建议
            suggestions = self._generate_query_suggestions(query)
            
            response = {
                'success': True,
                'intent': 'general',
                'message': '我不太确定您的查询意图，以下是一些建议：',
                'suggestions': suggestions,
                'session_id': session_id
            }
            
            # 记录助手回复
            self.add_to_history(session_id, 'assistant', response['message'])
            
            return response
            
        except Exception as e:
            logger.error(f"通用查询处理错误: {e}")
            return {
                'success': False,
                'error': f'通用查询处理失败: {str(e)}',
                'session_id': session_id
            }
    
    def _get_metadata_for_query(self, entities: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        """为查询获取相关元数据"""
        metadata = {}
        
        try:
            if 'tables' in entities:
                metadata['tables'] = {}
                for table_name in entities['tables']:
                    # 检查缓存
                    cache_key = f"table_{table_name}"
                    if cache_key in self.contexts[session_id].metadata_cache:
                        metadata['tables'][table_name] = self.contexts[session_id].metadata_cache[cache_key]
                    else:
                        result = asset_understanding.analyze_table_structure(table_name)
                        if result['success']:
                            metadata['tables'][table_name] = result
                            # 缓存结果
                            self.contexts[session_id].metadata_cache[cache_key] = result
            
            return metadata
            
        except Exception as e:
            logger.error(f"获取元数据错误: {e}")
            return {}
    
    def _execute_sql(self, sql: str) -> Dict[str, Any]:
        """执行SQL查询"""
        try:
            # 这里应该使用SQL执行器，但为了简化，直接使用数据库管理器
            result = db_manager.execute_query(sql)
            
            return {
                'success': True,
                'data': result,
                'statistics': {
                    'row_count': len(result) if result else 0,
                    'execution_time': 0  # 简化处理，不计算执行时间
                }
            }
                
        except Exception as e:
            logger.error(f"SQL执行错误: {e}")
            return {
                'success': False,
                'error': f'SQL执行失败: {str(e)}'
            }
    
    def _generate_query_suggestions(self, query: str) -> List[str]:
        """生成查询建议"""
        suggestions = [
            "查询所有表的信息",
            "获取特定表的结构",
            "执行数据查询",
            "分析字段含义"
        ]
        
        # 根据查询内容生成更具体的建议
        if '客户' in query:
            suggestions.insert(0, "查询客户信息")
        elif '订单' in query:
            suggestions.insert(0, "查询订单信息")
        elif '统计' in query:
            suggestions.insert(0, "统计数据汇总")
        
        return suggestions[:5]  # 返回最多5个建议
    
    def get_conversation_history(self, session_id: str) -> Dict[str, Any]:
        """获取对话历史"""
        if session_id not in self.contexts:
            return {
                'success': False,
                'error': '会话不存在',
                'session_id': session_id
            }
        
        context = self.contexts[session_id]
        return {
            'success': True,
            'session_id': session_id,
            'history': context.history,
            'created_at': context.created_at.isoformat(),
            'updated_at': context.updated_at.isoformat()
        }
    
    def clear_conversation(self, session_id: str) -> Dict[str, Any]:
        """清空对话历史"""
        if session_id in self.contexts:
            self.contexts[session_id].history.clear()
            self.contexts[session_id].metadata_cache.clear()
            self.contexts[session_id].updated_at = datetime.now()
            
            return {
                'success': True,
                'message': '对话历史已清空',
                'session_id': session_id
            }
        else:
            return {
                'success': False,
                'error': '会话不存在',
                'session_id': session_id
            }
    
    def get_agent_status(self) -> Dict[str, Any]:
        """获取所有agent的状态"""
        try:
            status = {
                'success': True,
                'manager': {
                    'status': 'active',
                    'sessions': len(self.contexts),
                    'current_session': self.current_session
                },
                'agents': {
                    'metadata': {
                        'understanding': 'active',
                        'recommender': 'active'
                    },
                    'query': {
                        'intent_parser': 'active',
                        'code_generator': 'active'
                    },
                    'text2sql': {
                        'processor': 'active'
                    }
                },
                'database': {
                    'connected': self._test_database_connection()
                }
            }
            
            return status
            
        except Exception as e:
            logger.error(f"获取agent状态错误: {e}")
            return {
                'success': False,
                'error': f'获取状态失败: {str(e)}'
            }
    
    def _test_database_connection(self) -> bool:
        """测试数据库连接"""
        try:
            result = db_manager.get_connection()
            return result is not None
        except:
            return False

    def process_text2sql_query(self, query: str, session_id: str = 'default') -> Dict[str, Any]:
        """专门处理Text2SQL查询的方法"""
        try:
            # 确保会话存在
            if session_id not in self.contexts:
                self.create_session(session_id)
            
            # 记录用户查询
            self.add_to_history(session_id, 'user', query)
            
            logger.info(f"处理Text2SQL查询 [{session_id}]: {query}")
            
            # 直接使用Text2SQL处理器
            text2sql_instance = self.agents['text2sql']['processor']
            result = text2sql_instance.process_query(query, session_id)
            
            if result['success']:
                # 记录助手回复
                self.add_to_history(session_id, 'assistant', 
                                  result['explanation'],
                                  {'sql': result['sql_query'], 'result_count': result['row_count']})
                
                # 添加agent信息
                result['agent'] = 'text2sql'
                result['intent'] = 'data_retrieval'
                
                logger.info(f"Text2SQL查询成功，返回{result['row_count']}行结果")
            else:
                logger.error(f"Text2SQL查询失败: {result['error']}")
            
            return result
            
        except Exception as e:
            logger.error(f"Text2SQL查询处理错误: {e}")
            return {
                'success': False,
                'error': f'Text2SQL查询处理失败: {str(e)}',
                'session_id': session_id,
                'agent': 'text2sql'
            }
    
    def get_text2sql_table_info(self) -> Dict[str, Any]:
        """获取Text2SQL的表信息"""
        try:
            text2sql_instance = self.agents['text2sql']['processor']
            return text2sql_instance.get_table_info()
        except Exception as e:
            logger.error(f"获取Text2SQL表信息失败: {e}")
            return {
                'success': False,
                'error': f'获取表信息失败: {str(e)}'
            }

# 创建全局agent管理器实例
agent_manager = AgentManager()