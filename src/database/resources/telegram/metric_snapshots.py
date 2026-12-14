"""Read dated counter snapshots without updating the current article tables."""

from datetime import datetime, timedelta, timezone
from math import isfinite

from telethon import TelegramClient
from telethon.errors import FloodWaitError, RPCError
from telethon.tl.functions.channels import GetFullChannelRequest
from telethon.tl.types import Channel

from ...ids_converter import article_id_for, resource_id_for
from .adapter import TelegramSource
from .collector import reaction_count


DAILY_AGES_HOURS = tuple(range(24, 169, 24))
DAILY_TOLERANCE_HOURS = 12


def collection_windows(ages, tolerance):
    """Merge touching age windows so a daily collection reads each history once."""
    windows = []
    for age in sorted(set(ages)):
        start, end = age - tolerance, age + tolerance
        if windows and start <= windows[-1][1]:
            windows[-1] = windows[-1][0], end
        else:
            windows.append((start, end))
    return windows


async def collect_snapshots(addresses, *, ages, tolerance, store, limit=1000):
    """Save only actual readings near the requested ages, in hours."""
    if (not ages or any(not isfinite(age) or age <= 0 for age in ages)
            or not 0 < tolerance < min(ages) or limit < 1):
        raise ValueError("Provide positive snapshot ages, a smaller positive tolerance and a positive limit")
    ages = sorted(set(ages))
    windows = collection_windows(ages, tolerance)
    totals = {"channels": 0, "failed_channels": 0, "snapshots": 0}
    client = TelegramClient(*TelegramSource._client_arguments(), timeout=10,
                            connection_retries=1, flood_sleep_threshold=20)
    await client.connect()
    try:
        if not await client.is_user_authorized():
            raise ValueError("Run the Telegram login command before collecting snapshots")
        for index, address in enumerate(addresses):
            try:
                channel = await client.get_entity(address)
                if not isinstance(channel, Channel):
                    raise ValueError("Expected a Telegram channel")
                metadata = await client(GetFullChannelRequest(channel))
                audience = metadata.full_chat.participants_count or getattr(channel, "participants_count", None)
                if not audience:
                    raise ValueError("Channel audience is unavailable")
                resource = str(resource_id_for("TG", channel.id))
                count = 0
                seen = set()
                by_age = dict.fromkeys(ages, 0)
                for minimum_age, maximum_age in windows:
                    as_of = datetime.now(timezone.utc)
                    oldest = as_of - timedelta(hours=maximum_age)
                    newest = as_of - timedelta(hours=minimum_age)
                    async for message in client.iter_messages(channel, offset_date=newest):
                        if message.date < oldest:
                            break
                        if message.id in seen:
                            continue
                        observed = datetime.now(timezone.utc)
                        actual_age = (observed - message.date).total_seconds() / 3600
                        closest = min(ages, key=lambda age: abs(actual_age - age))
                        if abs(actual_age - closest) > tolerance or by_age[closest] >= limit:
                            continue
                        body = (message.raw_text or "").strip()
                        views = getattr(message, "views", None)
                        reactions = reaction_count(message)
                        comments = getattr(getattr(message, "replies", None), "replies", None)
                        if not body or not views or reactions is None or comments is None:
                            continue
                        await store(dict(article_id=str(article_id_for("TG", channel.id, message.id)),
                            resource_id=resource, resource_name=channel.title, source="TG", text=body,
                            post_url=(f"https://t.me/{channel.username.lower()}/{message.id}" if channel.username
                                      else f"https://t.me/c/{channel.id}/{message.id}"),
                            published_at=message.date.isoformat(), collected_at=observed.isoformat(),
                            audience=audience, views=views, reactions=reactions, comments=comments))
                        count += 1
                        by_age[closest] += 1
                        totals['snapshots'] += 1
                        seen.add(message.id)
                totals["channels"] += 1
                print(f"{address}: {count} snapshots", flush=True)
            except FloodWaitError as error:
                totals['retry_after_seconds'] = error.seconds
                totals['remaining_addresses'] = addresses[index:]
                print(f"Telegram rate limit: retry in {error.seconds} seconds", flush=True)
                break
            except (RPCError, OSError, ValueError) as error:
                totals["failed_channels"] += 1
                print(f"{address}: {type(error).__name__}", flush=True)
    finally:
        await client.disconnect()
    return totals
