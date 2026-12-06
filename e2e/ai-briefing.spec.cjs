const { test, expect } = require('@playwright/test');

const source = { id: 'openai', name: 'OpenAI News', url: 'https://openai.com/news/', status: 'ok', recentItems: 6, rejected: 0 };

function fixture(time = new Date()) {
    const generatedAt = time.toISOString();
    const date = generatedAt.slice(0, 10);
    const edition = {
        schemaVersion: 1, date, generatedAt, coverage: 'complete', windowDays: 7, sources: [source],
        items: Array.from({ length: 6 }, (_, i) => ({
            id: 'item-' + i,
            title: 'AI headline ' + (i + 1),
            url: 'https://openai.com/news/example-' + i,
            publishedAt: generatedAt,
            category: i < 2 ? 'research' : i < 4 ? 'releases' : 'developer',
            sources: [{ id: source.id, name: source.name, url: source.url }],
            readingLens: 'Read the original and check its evaluation methodology.'
        }))
    };
    return {
        edition,
        index: { schemaVersion: 1, editions: [{ date, generatedAt, count: 6 }] },
        status: { schemaVersion: 1, attemptedAt: generatedAt, successfulSources: 1, totalSources: 1, sources: [source] }
    };
}

async function mockBriefing(page, data, archived) {
    await page.route('**/data/ai-briefing/*.json', route => {
        const file = new URL(route.request().url()).pathname.split('/').pop();
        const payload = file === 'index.json' ? data.index : file === 'status.json' ? data.status
            : archived && file === archived.date + '.json' ? archived : data.edition;
        return route.fulfill({ json: payload });
    });
}

test('briefing shows attributed headlines, accessible filters, and dated archive editions', async ({ page }) => {
    const data = fixture();
    const old = fixture(new Date(Date.now() - 2 * 86400000)).edition;
    data.index.editions.push({ date: old.date, generatedAt: old.generatedAt, count: old.items.length });
    await mockBriefing(page, data, old);
    await page.goto('/ai-briefing.html');
    await expect(page.locator('.briefing-card')).toHaveCount(6);
    await expect(page.locator('#briefingWarning')).toBeHidden();
    await expect(page.locator('.briefing-card time').first()).toHaveAttribute('datetime', data.edition.generatedAt);
    const original = page.locator('.briefing-card h3 a').first();
    await expect(original).toHaveAttribute('href', 'https://openai.com/news/example-0');
    await expect(original).toHaveAttribute('rel', 'noopener noreferrer');
    await expect(original).toHaveAccessibleName(/opens in a new tab/);
    await page.getByRole('button', { name: 'Research', exact: true }).click();
    await expect(page.locator('.briefing-card')).toHaveCount(2);
    await expect(page.getByRole('button', { name: 'Research', exact: true })).toHaveAttribute('aria-pressed', 'true');
    await page.locator('#briefingEdition').selectOption(old.date);
    await expect(page.locator('#briefingStatus')).toContainText(old.date);
    await expect(page.locator('#briefingWarning')).toContainText('archived edition');
    await expect(page.locator('.briefing-card')).toHaveCount(2);
    await page.getByRole('button', { name: 'All updates' }).click();
    await expect(page.locator('.briefing-card')).toHaveCount(6);
});

test('stale data and a total collection failure keep the previous edition visibly labelled', async ({ page }) => {
    const data = fixture(new Date(Date.now() - 48 * 3600000));
    data.status.attemptedAt = new Date().toISOString();
    data.status.successfulSources = 0;
    data.status.sources = [{ ...source, status: 'error', error: 'HTTP 503' }];
    await mockBriefing(page, data);
    await page.goto('/ai-briefing.html');
    await expect(page.locator('.briefing-card')).toHaveCount(6);
    await expect(page.locator('#briefingWarning')).toContainText('Stale edition');
    await expect(page.locator('#briefingWarning')).toContainText('failed for every source');
    await page.getByText('Collection coverage and source health', { exact: true }).click();
    await expect(page.locator('#briefingCoverage')).toContainText('HTTP 503');
});

test('briefing download errors can be retried and unsafe published links are rejected', async ({ page }) => {
    await page.route('**/data/ai-briefing/*.json', route => route.fulfill({ status: 503, body: 'Unavailable' }));
    await page.goto('/ai-briefing.html');
    await expect(page.locator('#briefingError')).toBeVisible();
    await expect(page.locator('#briefingErrorText')).toContainText('No fresh briefing is being claimed');
    await expect(page.locator('#briefing-sources')).toBeVisible();
    await expect(page.locator('.briefing-card')).toHaveCount(0);
    await page.unroute('**/data/ai-briefing/*.json');
    const data = fixture();
    await mockBriefing(page, data);
    await page.getByRole('button', { name: 'Retry briefing' }).click();
    await expect(page.locator('.briefing-card')).toHaveCount(6);
    data.edition.items[0].url = 'javascript:alert(1)';
    await page.reload();
    await expect(page.locator('#briefingErrorText')).toContainText('invalid format');
    await expect(page.locator('.briefing-card')).toHaveCount(0);
});
