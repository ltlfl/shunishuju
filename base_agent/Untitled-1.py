"""
多智能体系统配置文件
"""
import os

# 数据库配置
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'database': 'bank_data',
    'charset': 'utf8mb4'
}

# 智能体配置
AGENT_CONFIG = {
    'base_agent': {
        'enabled_tools': ['sql_executor', 'python_engine', 'api_client'],
        'max_query_time': 30,  # 秒
        'slow_query_threshold': 10  # 秒
    },
    'metadata_agent': {
        'enabled_capabilities': ['asset_understanding', 'data_recommender'],
        'cache_ttl': 3600  # 缓存1小时
    },
    'query_agent': {
        'enabled_models': ['intent_parser', 'code_generator'],
        'max_context_rounds': 5
    }
}

# API配置
API_CONFIG = {
    'host': 'localhost',
    'port': 8000,
    'debug': True
}

# 日志配置
LOG_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': 'logs/multi_agent.log'
}