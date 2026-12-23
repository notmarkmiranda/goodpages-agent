/**
 * Real YearFacts for the goodpages-recap dataset, computed by Good Pages' own
 * buildYearFacts (so no stats math is reimplemented here), plus the cards the
 * app would show for them (yearCards).
 *
 *   node --experimental-strip-types scripts/year_facts.mts <prettygoodreads> facts <year-input.json>
 *   node --experimental-strip-types scripts/year_facts.mts <prettygoodreads> cards <year-facts.json>
 *
 * `facts` reads {year, cutoff, input: YearInput} (YearInput as in Good Pages
 * src/lib/yearInPages.ts) and prints {facts, shownCards}. `cards` reads a
 * YearFacts JSON (hand-built edge cases) and prints the card ids shown.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const [goodPages, mode, file] = process.argv.slice(2);
const lib = resolve(goodPages, 'src/lib');
const { buildYearFacts } = await import(`${lib}/yearInPages.ts`);
const { yearCards } = await import(`${lib}/yearCards.ts`);

const data = JSON.parse(readFileSync(file, 'utf8'));
const shown = (facts: unknown) => yearCards(facts).map((c: { id: string }) => c.id);

if (mode === 'facts') {
	const facts = buildYearFacts(data.input, data.year, data.cutoff);
	console.log(JSON.stringify({ facts, shownCards: shown(facts) }, null, 1));
} else {
	console.log(JSON.stringify(shown(data)));
}
