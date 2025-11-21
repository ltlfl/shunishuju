"""
代码生成模块 - 查询智能体的核心组件（集成LLM版本）
"""
import logging
from typing import Dict, Any, List, Optional
from .intent_parser import ParsedIntent, QueryType, QueryIntent
from utils.database import db_manager
from metdata_agent import data_recommender

# 导入LLM客户端
try:
    from utils.llm_client import llm_client, initialize_llm_client
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    logging.warning("LLM客户端不可用，将使用基于规则的代码生成")

class CodeGenerator:
    """代码生成器（集成LLM版本）"""

    def __init__(self, use_llm: bool = True):
        self.logger = logging.getLogger(__name__)
        self.use_llm = use_llm and LLM_AVAILABLE
         # 延迟初始化LLM客户端
        self.llm_client = None
        
        if self.use_llm:
            self.logger.info("代码生成器初始化完成，使用LLM增强生成")
        else:
            self.logger.info("代码生成器初始化完成，使用基于规则的生成")
    
    def generate_sql(self, parsed_intent: ParsedIntent, schema_info: str = None) -> Dict[str, Any]:
        """
        生成SQL查询语句（集成LLM版本）
        
        Args:
            parsed_intent: 解析后的意图
            schema_info: 数据库模式信息
            
        Returns:
            生成结果
        """
        try:
            # 首先尝试使用LLM生成
            if self.use_llm and parsed_intent.llm_analysis:
                llm_result = self._generate_with_llm(parsed_intent.raw_query, schema_info, parsed_intent.llm_analysis)
                if llm_result['success']:
                    return self._format_llm_result(llm_result['result'], parsed_intent)
                else:
                    self.logger.warning(f"LLM SQL生成失败，回退到规则生成: {llm_result.get('error', '未知错误')}")
            
            # 回退到基于规则的生成
            return self._generate_with_rules(parsed_intent)
            
        except Exception as e:
            self.logger.error(f"SQL生成失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'sql_query': None
            }
    
    def _generate_with_llm(self, query: str, schema_info: str, intent_info: Dict = None) -> Dict[str, Any]:
        """使用LLM生成SQL"""
        try:
            if self.llm_client is None:
                self.llm_client = initialize_llm_client()
                if self.llm_client is None:
                    return {'success': False, 'error': 'LLM客户端初始化失败'}
            
            return self.llm_client.generate_sql(query, schema_info, intent_info)
        except Exception as e:
            self.logger.error(f"LLM SQL生成调用失败: {e}")
            return {'success': False, 'error': str(e)}
    
    def _format_llm_result(self, llm_result: Dict[str, Any], parsed_intent: ParsedIntent) -> Dict[str, Any]:
        """格式化LLM生成结果"""
        try:
            sql_query = llm_result.get('sql', '')
            explanation = llm_result.get('explanation', '')
            tables_used = llm_result.get('tables_used', [])
            fields_used = llm_result.get('fields_used', [])
            confidence = llm_result.get('confidence', 0.8)
            alternatives = llm_result.get('alternatives', [])
            
            # 验证SQL
            validation_result = self._validate_sql(sql_query)
            
            return {
                'success': True,
                'sql_query': sql_query,
                'explanation': explanation,
                'tables_used': tables_used,
                'fields_used': fields_used,
                'confidence': confidence,
                'alternatives': alternatives,
                'validation': validation_result,
                'intent': parsed_intent,
                'generation_method': 'llm',
                'llm_result': llm_result
            }
            
        except Exception as e:
            self.logger.error(f"LLM结果格式化失败: {e}")
            # 回退到规则生成
            return self._generate_with_rules(parsed_intent)
    
    def _generate_with_rules(self, parsed_intent: ParsedIntent) -> Dict[str, Any]:
        """使用基于规则的方法生成SQL（原有逻辑）"""
        try:
            # 获取推荐的表
            table_recommendations = data_recommender.recommend_tables(
                parsed_intent.raw_query, limit=3
            )
            
            if not table_recommendations['success'] or not table_recommendations['recommendations']:
                return {
                    'success': False,
                    'error': '无法确定要查询的表',
                    'suggestions': ['请明确指定要查询的表名']
                }
            
            # 选择最相关的表
            primary_table = table_recommendations['recommendations'][0]['table_name']
            
            # 生成SQL
            sql_query = self._build_sql_query(parsed_intent, primary_table)
            
            # 验证SQL
            validation_result = self._validate_sql(sql_query)
            
            return {
                'success': True,
                'sql_query': sql_query,
                'primary_table': primary_table,
                'validation': validation_result,
                'intent': parsed_intent,
                'confidence': parsed_intent.confidence,
                'explanation': self._generate_explanation(parsed_intent, sql_query),
                'generation_method': 'rules'
            }
            
        except Exception as e:
            self.logger.error(f"规则SQL生成失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'sql_query': None
            }
    
    def _build_sql_query(self, parsed_intent: ParsedIntent, primary_table: str) -> str:
        """构建SQL查询"""
        sql_parts = []
        
        # SELECT子句
        select_clause = self._build_select_clause(parsed_intent, primary_table)
        sql_parts.append(f"SELECT {select_clause}")
        
        # FROM子句
        sql_parts.append(f"FROM {primary_table}")
        
        # JOIN子句
        join_clauses = self._build_join_clauses(parsed_intent, primary_table)
        sql_parts.extend(join_clauses)
        
        # WHERE子句
        where_clause = self._build_where_clause(parsed_intent)
        if where_clause:
            sql_parts.append(f"WHERE {where_clause}")
        
        # GROUP BY子句
        group_by_clause = self._build_group_by_clause(parsed_intent)
        if group_by_clause:
            sql_parts.append(f"GROUP BY {group_by_clause}")
        
        # HAVING子句
        having_clause = self._build_having_clause(parsed_intent)
        if having_clause:
            sql_parts.append(f"HAVING {having_clause}")
        
        # ORDER BY子句
        order_by_clause = self._build_order_by_clause(parsed_intent)
        if order_by_clause:
            sql_parts.append(f"ORDER BY {order_by_clause}")
        
        # LIMIT子句
        limit_clause = self._build_limit_clause(parsed_intent)
        if limit_clause:
            sql_parts.append(limit_clause)
        
        return " ".join(sql_parts)
    
    def _build_select_clause(self, parsed_intent: ParsedIntent, table_name: str) -> str:
        """构建SELECT子句"""
        # 如果有聚合函数，优先使用聚合
        if parsed_intent.aggregations:
            agg_parts = []
            for agg in parsed_intent.aggregations:
                field = agg['field']
                if field == '*':
                    agg_parts.append(f"{agg['function'].upper()}(*)")
                else:
                    agg_parts.append(f"{agg['function'].upper()}({field})")
            
            # 如果还有其他字段，也需要包含
            if parsed_intent.attributes:
                field_recommendations = data_recommender.recommend_fields(
                    table_name, parsed_intent.raw_query, limit=5
                )
                if field_recommendations['success']:
                    for field_rec in field_recommendations['recommendations']:
                        field_name = field_rec['field_name']
                        if field_name not in [agg['field'] for agg in parsed_intent.aggregations]:
                            agg_parts.append(field_name)
            
            return ", ".join(agg_parts) if agg_parts else "*"
        
        # 如果指定了属性字段
        if parsed_intent.attributes:
            field_recommendations = data_recommender.recommend_fields(
                table_name, parsed_intent.raw_query, limit=10
            )
            
            if field_recommendations['success']:
                selected_fields = []
                for field_rec in field_recommendations['recommendations']:
                    selected_fields.append(field_rec['field_name'])
                
                return ", ".join(selected_fields) if selected_fields else "*"
        
        # 默认选择所有字段
        return "*"
    
    def _build_join_clauses(self, parsed_intent: ParsedIntent, primary_table: str) -> List[str]:
        """构建JOIN子句"""
        join_clauses = []
        
        if parsed_intent.query_type == QueryType.JOIN:
            # 获取所有推荐的表
            table_recommendations = data_recommender.recommend_tables(
                parsed_intent.raw_query, limit=5
            )
            
            if table_recommendations['success'] and len(table_recommendations['recommendations']) > 1:
                tables = [rec['table_name'] for rec in table_recommendations['recommendations']]
                
                # 建议连接关系
                join_suggestions = data_recommender.suggest_joins(tables)
                
                if join_suggestions['success']:
                    for join in join_suggestions['suggestions']:
                        if join['table1'] == primary_table:
                            join_clauses.append(
                                f"{join['join_type']} {join['table2']} ON {join['on_condition']}"
                            )
                        elif join['table2'] == primary_table:
                            join_clauses.append(
                                f"{join['join_type']} {join['table1']} ON {join['on_condition']}"
                            )
        
        return join_clauses
    
    def _build_where_clause(self, parsed_intent: ParsedIntent) -> str:
        """构建WHERE子句"""
        if not parsed_intent.conditions:
            return ""
        
        condition_parts = []
        for condition in parsed_intent.conditions:
            field = condition['field']
            operator = condition['operator']
            value = condition['value']
            
            # 处理值
            if value.isdigit():
                formatted_value = value
            elif value.replace('.', '').isdigit():
                formatted_value = value
            else:
                formatted_value = f"'{value}'"
            
            condition_parts.append(f"{field} {operator} {formatted_value}")
        
        return " AND ".join(condition_parts)
    
    def _build_group_by_clause(self, parsed_intent: ParsedIntent) -> str:
        """构建GROUP BY子句"""
        if not parsed_intent.aggregations:
            return ""
        
        # 如果有聚合函数，需要按非聚合字段分组
        group_fields = []
        if parsed_intent.attributes:
            group_fields.extend(parsed_intent.attributes)
        
        return ", ".join(group_fields) if group_fields else ""
    
    def _build_having_clause(self, parsed_intent: ParsedIntent) -> str:
        """构建HAVING子句"""
        # 目前简化处理，实际应该根据聚合条件生成
        return ""
    
    def _build_order_by_clause(self, parsed_intent: ParsedIntent) -> str:
        """构建ORDER BY子句"""
        if not parsed_intent.order_by:
            return ""
        
        order_parts = []
        for order in parsed_intent.order_by:
            field = order['field']
            direction = order.get('direction', 'asc').upper()
            order_parts.append(f"{field} {direction}")
        
        return ", ".join(order_parts)
    
    def _build_limit_clause(self, parsed_intent: ParsedIntent) -> str:
        """构建LIMIT子句"""
        if parsed_intent.limit:
            return f"LIMIT {parsed_intent.limit}"
        return ""
    
    def _validate_sql(self, sql_query: str) -> Dict[str, Any]:
        """验证SQL查询"""
        try:
            # 简单的SQL语法检查
            if not sql_query.strip():
                return {'valid': False, 'error': 'SQL查询为空'}
            
            # 检查基本关键字
            sql_upper = sql_query.upper()
            if not sql_upper.startswith('SELECT'):
                return {'valid': False, 'error': 'SQL查询必须以SELECT开始'}
            
            if 'FROM' not in sql_upper:
                return {'valid': False, 'error': 'SQL查询缺少FROM子句'}
            
            # 可以添加更多验证规则
            return {'valid': True, 'message': 'SQL语法检查通过'}
            
        except Exception as e:
            return {'valid': False, 'error': f'SQL验证失败: {str(e)}'}
    
    def _generate_explanation(self, parsed_intent: ParsedIntent, sql_query: str) -> str:
        """生成查询解释"""
        explanation_parts = []
        
        # 基于意图生成解释
        intent_descriptions = {
            QueryIntent.DATA_RETRIEVAL: "检索数据",
            QueryIntent.DATA_ANALYSIS: "分析数据",
            QueryIntent.DATA_SUMMARY: "汇总数据",
            QueryIntent.DATA_COMPARISON: "比较数据",
            QueryIntent.DATA_RANKING: "排序数据",
            QueryIntent.DATA_COUNT: "统计数据",
            QueryIntent.DATA_VALIDATION: "验证数据"
        }
        
        intent_desc = intent_descriptions.get(parsed_intent.intent, "查询数据")
        explanation_parts.append(f"此查询用于{intent_desc}")
        
        # 添加条件说明
        if parsed_intent.conditions:
            condition_desc = "，满足条件："
            condition_parts = []
            for condition in parsed_intent.conditions:
                condition_parts.append(f"{condition['field']}{condition['operator']}{condition['value']}")
            condition_desc += "且".join(condition_parts)
            explanation_parts.append(condition_desc)
        
        # 添加聚合说明
        if parsed_intent.aggregations:
            agg_desc = "，使用聚合函数："
            agg_parts = []
            for agg in parsed_intent.aggregations:
                agg_parts.append(f"{agg['function']}({agg['field']})")
            agg_desc += "、".join(agg_parts)
            explanation_parts.append(agg_desc)
        
        # 添加排序说明
        if parsed_intent.order_by:
            order_desc = "，按"
            order_parts = []
            for order in parsed_intent.order_by:
                direction = "升序" if order.get('direction') == 'asc' else "降序"
                order_parts.append(f"{order['field']}{direction}")
            order_desc += "、".join(order_parts)
            explanation_parts.append(order_desc)
        
        # 添加限制说明
        if parsed_intent.limit:
            explanation_parts.append(f"，限制返回{parsed_intent.limit}条记录")
        
        return "".join(explanation_parts) + "。"