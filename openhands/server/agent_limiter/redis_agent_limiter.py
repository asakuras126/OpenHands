"""Redis-based distributed agent rate limiter implementation."""

import time
import json
import redis.asyncio as redis
from redis.exceptions import RedisError

from openhands.core.logger import openhands_logger as logger


def normalize_agent_type(agent_type: str) -> str:
    """Normalize agent type to ensure it ends with 'Agent'.

    Args:
        agent_type: The original agent type name

    Returns:
        Normalized agent type that always ends with 'Agent'
    """
    if not agent_type.endswith('Agent'):
        return f'{agent_type}Agent'
    return agent_type


class AgentLimitExceededError(Exception):
    """Raised when agent limit is exceeded."""

    def __init__(self, user_id: str, agent_type: str, current_count: int, limit: int):
        self.user_id = user_id
        self.agent_type = normalize_agent_type(agent_type)
        self.current_count = current_count
        self.limit = limit
        super().__init__(
            f'Agent limit exceeded for user {user_id}, agent_type {self.agent_type}: ' f'{current_count}/{limit}'
        )


class RedisAgentLimiter:
    """Redis-based agent rate limiter using sorted sets.

    Uses Redis zset to maintain active sessions for each env+user+agent_type combination.
    Key format: agent_limit:{env}:{agent_type}:{user_id}
    Value: session_id
    Score: last_active_timestamp
    """

    def __init__(
        self,
        redis_url: str,
        agent_limits: dict[str, int],
        session_timeout: int = 60,  # 30 minutes
        key_expiration: int = 3600,  # 1 hour
        env: str = 'default',
    ):
        """Initialize the Redis agent limiter.

        Args:
            redis_url: Redis connection URL
            agent_limits: Dict mapping agent_type to max concurrent sessions
            session_timeout: Session timeout in seconds
            key_expiration: Redis key expiration time in seconds (TTL)
            env: Environment identifier (e.g., "dev", "test", "prod")
        """
        self.redis_url = redis_url
        self.agent_limits = agent_limits
        self.session_timeout = session_timeout
        self.key_expiration = key_expiration
        self.env = env

        # Initialize Redis connection
        self.redis_client = redis.from_url(redis_url, decode_responses=True)
        logger.info(f'Initialized async Redis client for {redis_url}')

    def _get_key(self, user_id: str, agent_type: str) -> str:
        """Generate Redis key for env+agent_type+user_id combination."""
        normalized_agent_type = normalize_agent_type(agent_type)
        return f'agent_limit:{self.env}:{normalized_agent_type}:{user_id}'

    def _get_whitelist_key(self) -> str:
        """Generate Redis key for whitelist in current environment."""
        return f'whitelist:agent_limit:{self.env}'

    async def _get_whitelist_limits(self, user_id: str) -> dict[str, int] | None:
        """Get whitelist agent limits for user.

        Args:
            user_id: User identifier

        Returns:
            Dict mapping agent_type to limit, or None if user is not whitelisted
        """
        try:
            whitelist_key = self._get_whitelist_key()
            logger.info(f"whitelist_key: {whitelist_key}")

            # Try to get whitelist limits from hash
            limits_json = await self.redis_client.hget(whitelist_key, user_id)
            if limits_json:
                limits_data = json.loads(limits_json)
                agent_limits = limits_data.get('agent_limits', {})
                # 移除None值
                agent_limits = {k: v for k, v in agent_limits.items() if v is not None}
                logger.info(f'User {user_id} is whitelisted with new format limits: {agent_limits}')
                return agent_limits
            else:
                return None
        except Exception as e:
            logger.warning(f'Error checking whitelist for user {user_id}: {e}')
            return None  # Default to not whitelisted on error

    async def can_create_session(self, user_id: str, agent_type: str, session_id: str = None) -> tuple[bool, int, int]:
        """Check if user can create a new session for the agent type.

        Args:
            user_id: User identifier
            agent_type: Agent type (e.g., "CodeActAgent")
            session_id: Optional session ID to check if it's already registered

        Returns:
            Tuple of (can_create, current_count, limit)
        """
        try:
            normalized_agent_type = normalize_agent_type(agent_type)
            logger.info(f'Checking agent limit for user {user_id}, agent_type {agent_type} '
                        f'-> {normalized_agent_type}, session_id {session_id}')

            # Check whitelist first - whitelisted users use their custom limits
            whitelist_limits = await self._get_whitelist_limits(user_id)
            if whitelist_limits is not None:
                # User is whitelisted, use their custom limits
                limit = whitelist_limits.get(normalized_agent_type, 0)
                logger.info(f'User {user_id} using whitelist limit {limit} for agent_type {normalized_agent_type}')
            else:
                # User not whitelisted, use default limits
                limit = self.agent_limits.get(normalized_agent_type, 0)

            if limit <= 0:
                return True, 0, 0  # No limit configured

            key = self._get_key(user_id, agent_type)
            current_time = time.time()
            expired_threshold = current_time - self.session_timeout

            # Use pipeline for atomic operations
            async with self.redis_client.pipeline() as pipe:
                # Remove expired sessions first
                pipe.zremrangebyscore(key, 0, expired_threshold)

                # Check if this session is already registered and get count
                if session_id:
                    pipe.zscore(key, session_id)
                pipe.zcard(key)

                results = await pipe.execute()

                removed_count = results[0]
                if session_id:
                    session_score = results[1]
                    current_count = results[2]
                    session_exists = session_score is not None
                    if session_exists:
                        # Session already exists, allow (this is just an activity update)
                        return True, current_count, limit
                else:
                    current_count = results[1]

            can_create = current_count < limit
            return can_create, current_count, limit

        except RedisError as e:
            logger.exception(f'Redis error in can_create_session: {e}')
            # Fallback: allow session creation on Redis errors
            return True, 0, 0

    async def update_session_activity(self, user_id: str, agent_type: str, session_id: str) -> bool:
        """Update session activity timestamp.

        Args:
            user_id: User identifier
            agent_type: Agent type
            session_id: Session identifier

        Returns:
            True if update was successful
        """
        try:
            normalized_agent_type = normalize_agent_type(agent_type)
            key = self._get_key(user_id, agent_type)
            current_time = time.time()

            # Use pipeline for atomic operations
            async with self.redis_client.pipeline() as pipe:
                # Update session score (last active time) and set key expiration
                pipe.zadd(key, {session_id: current_time})
                pipe.expire(key, self.key_expiration)
                await pipe.execute()

            logger.debug(f'Updated session activity for user {user_id}, '
                         f'agent_type {agent_type} -> {normalized_agent_type}, session_id {session_id}')
            return True

        except RedisError as e:
            logger.exception(f'Redis error in update_session_activity: {e}')
            return False

    async def remove_session(self, user_id: str, agent_type: str, session_id: str) -> bool:
        """Remove an agent session.

        Args:
            user_id: User identifier
            agent_type: Agent type
            session_id: Session identifier

        Returns:
            True if session was removed successfully
        """
        try:
            normalized_agent_type = normalize_agent_type(agent_type)
            key = self._get_key(user_id, agent_type)
            result = await self.redis_client.zrem(key, session_id)

            logger.info(f'Removed session {session_id} for user {user_id},'
                        f' agent_type {agent_type} -> {normalized_agent_type}')
            return result > 0

        except RedisError as e:
            logger.exception(f'Redis error in remove_session: {e}')
            return False

    async def close(self):
        """Close the limiter and cleanup resources."""
        if hasattr(self, 'redis_client'):
            await self.redis_client.aclose()
