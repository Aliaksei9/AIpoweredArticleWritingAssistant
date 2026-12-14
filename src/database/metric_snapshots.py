"""Storage and interchange for timestamped article counters."""

import json

from .training_window import training_bounds


def read_snapshot_file(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class ArticleMetricSnapshotTable:
    FIELDS = ("article_id", "resource_id", "source", "text", "published_at", "collected_at",
              "audience", "views", "reactions", "comments")
    INSERT = """INSERT INTO article_metric_snapshots
               (article_id, resource_id, source, text, published_at, collected_at,
                audience, views, reactions, comments, post_url)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (article_id, collected_at) DO UPDATE SET post_url = EXCLUDED.post_url
               WHERE article_metric_snapshots.post_url IS NULL AND EXCLUDED.post_url IS NOT NULL"""

    def __init__(self, conn):
        self.conn = conn

    def _values(self, row):
        return (*[row[key] for key in self.FIELDS], row.get('post_url'))

    async def add(self, row):
        await self.conn.execute(self.INSERT, self._values(row))

    async def add_many(self, rows):
        async with self.conn.transaction(), self.conn.cursor() as cursor:
            await cursor.executemany(self.INSERT, map(self._values, rows))

    async def list(self, *, training_as_of=None):
        query = "SELECT * FROM article_metric_snapshots"
        parameters = ()
        if training_as_of is not None:
            start, end = training_bounds(training_as_of)
            query += " WHERE published_at BETWEEN %s AND %s AND collected_at <= %s"
            parameters = (start, end, end)
        cursor = await self.conn.execute(query + " ORDER BY article_id, collected_at", parameters)
        return await cursor.fetchall()


