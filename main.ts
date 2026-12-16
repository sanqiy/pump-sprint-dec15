// Dec-15 sprint entry: patient, evidence-first paper trading on pump.fun curves.
//
// The replay charges curve fees on both legs, and the typical launch fades
// quickly, so this strategy treats inactivity as the default. A coin earns a
// single small buy only after several independent signs line up at once: a
// crowd of distinct buyers rather than one whale, buy-heavy lifetime volume,
// fresh net inflow without heavy recent distribution, a real reserve that has
// already accumulated, no creator sell, and a price drifting upward instead
// of spiking vertically or rolling over from its peak.
//
// Positions leave through whichever guard trips first: target profit, a
// trailing exit after a real run, a hard loss limit, a collapsing reserve,
// prolonged inactivity while underwater, or a maximum holding period. That
// rotation is also what lets the bot visit enough distinct coins. If the
// distinct-coin pace falls behind late in the window, a second, much smaller
// tier of relaxed entries opens; strict candidates always outrank it.
// Equity drawdown first shrinks stakes, then pauses ordinary entries.
//
// Decisions depend only on the batches delivered by the harness. There is no
// wall clock, randomness, network access, or environment input, so repeated
// runs over the same replay produce the same orders.

import { runBot } from './vendor/makefun-bot.ts';
import type { Batch, BotState, OrderInput } from './vendor/makefun-bot.ts';

const LAMPORTS = 1_000_000_000;

// Tunables are grouped by the question each one answers.
const CFG = {
  // How much to risk on one idea.
  normalStakeSol: 0.16,
  smallestUsefulStakeSol: 0.03,
  relaxedStakeSol: 0.013,
  relaxedStakeFloorSol: 0.011,
  // Where on the curve a coin becomes interesting, and where it stops being so.
  reserveFloorSol: 2,
  reserveCeilingSol: 16,
  relaxedReserveFloorSol: 0.8,
  youngestAgeSlots: 550,
  oldestAgeSlots: 850,
  relaxedOldestAgeSlots: 24_000,
  // Breadth and balance of demand.
  tradeFloor: 10,
  relaxedTradeFloor: 6,
  buyerFloor: 7,
  relaxedBuyerFloor: 4,
  lifetimeBuyShareFloor: 0.62,
  relaxedLifetimeBuyShareFloor: 0.5,
  whaleShareCeiling: 0.45,
  // Fresh flow, measured over a trailing slot window.
  flowWindowSlots: 900,
  recentNetFloorSol: 0.35,
  relaxedRecentNetFloorSol: 0.05,
  recentBuyFloor: 6,
  relaxedRecentBuyFloor: 3,
  recentSellShareCeiling: 0.55,
  // A qualifying book is worthless if trading has already gone quiet: strict
  // candidates traded this batch, but the relaxed scan can surface stale
  // coins whose flow window still looks healthy on paper.
  freshTradeGapSlots: 180,
  relaxedFreshTradeGapSlots: 600,
  // Price shape over a shorter trailing window.
  momentumWindowSlots: 700,
  momentumFloor: 0.04,
  relaxedMomentumFloor: -0.05,
  momentumCeiling: 0.7,
  peakPullbackCeiling: 0.3,
  priceSampleGapSlots: 25,
  // Exit rules, expressed as multiples of position cost unless noted.
  profitTarget: 1.28,
  relaxedProfitTarget: 1.15,
  trailArmMultiple: 1.18,
  trailKeepFraction: 0.9,
  lossLimit: 0.7,
  relaxedLossLimit: 0.85,
  reserveCollapseFraction: 0.45,
  longestHoldSlots: 2_200,
  relaxedLongestHoldSlots: 700,
  quietSlotsBeforeExit: 1_000,
  sellRetryGapSlots: 30,
  buyRetryGapSlots: 400,
  // Slippage tolerance handed to the harness, in basis points.
  buySlippageBps: 900,
  sellSlippageBps: 1_500,
  // Distinct-coin pacing and portfolio-level brakes.
  relaxedModeAfterSlots: 40_000,
  distinctCoinGoal: 22,
  paceSlotsPerCoin: 9_000,
  halveStakeDrawdown: 0.1,
  pauseEntriesDrawdown: 0.22,
};

interface FlowTick {
  slot: number;
  signedSol: number;
  wasBuy: boolean;
}

interface PriceTick {
  slot: number;
  price: number;
}

interface CoinBook {
  bornSlot: number;
  creator: string;
  tradeCount: number;
  distinctBuyers: Set<string>;
  boughtSol: number;
  soldSol: number;
  largestBuySol: number;
  creatorHasSold: boolean;
  highestPrice: number;
  latestTradeSlot: number;
  flow: FlowTick[];
  sampledPrices: PriceTick[];
}

interface HoldingNote {
  enteredThroughRelaxedTier: boolean;
  filledSlot: number;
  reserveAtEntrySol: number;
  bestExitValueSol: number;
  latestSellAttemptSlot: number;
}

const books = new Map<string, CoinBook>();
const coinsAlreadyBought = new Set<string>();
const latestBuyAttempt = new Map<string, number>();
const holdingNotes = new Map<string, HoldingNote>();
const relaxedBuyMints = new Set<string>();

let openingSlot: number | null = null;
let highestEquitySol = 0;

function freshBook(slot: number, creator: string): CoinBook {
  return {
    bornSlot: slot,
    creator,
    tradeCount: 0,
    distinctBuyers: new Set<string>(),
    boughtSol: 0,
    soldSol: 0,
    largestBuySol: 0,
    creatorHasSold: false,
    highestPrice: 0,
    latestTradeSlot: slot,
    flow: [],
    sampledPrices: [],
  };
}

function spotPrice(state: BotState, mint: string): number {
  const curve = state.curves.get(mint);
  if (curve === undefined || curve.virtual_token_reserves === 0n) return 0;
  return Number(curve.virtual_quote_reserves) / Number(curve.virtual_token_reserves);
}

// What selling the entire holding right now would return, after applying the
// constant-product curve math and an allowance for the curve fee.
function liquidationValueSol(state: BotState, mint: string): number {
  const holding = state.positions.get(mint);
  const curve = state.curves.get(mint);
  if (holding === undefined || curve === undefined) return 0;
  const quoteSideSol = Number(curve.virtual_quote_reserves) / LAMPORTS;
  const tokenSide = Number(curve.virtual_token_reserves);
  const ourTokens = Number(holding.token_amount);
  if (tokenSide <= 0 || ourTokens <= 0) return 0;
  const grossOutSol = quoteSideSol - (quoteSideSol * tokenSide) / (tokenSide + ourTokens);
  return grossOutSol * 0.9875;
}

function accountEquitySol(state: BotState): number {
  let total = Number(state.cash) / LAMPORTS;
  for (const mint of state.positions.keys()) total += liquidationValueSol(state, mint);
  return total;
}

function dropOldTicks(book: CoinBook, nowSlot: number): void {
  const flowCutoff = nowSlot - CFG.flowWindowSlots;
  book.flow = book.flow.filter((tick) => tick.slot >= flowCutoff);
  const priceCutoff = nowSlot - CFG.momentumWindowSlots - 400;
  while (book.sampledPrices.length > 1 && book.sampledPrices[0].slot < priceCutoff) {
    book.sampledPrices.shift();
  }
}

// Fold one batch into the per-coin ledgers. Coins first noticed through a
// trade (their creation predates the replay window) get their birth anchored
// at first sight; the flow filters still judge them on observed behaviour.
function absorbBatch(state: BotState, batch: Batch): void {
  for (const event of batch.events) {
    if (event.event === 'CreateEvent') {
      if (!books.has(event.mint)) books.set(event.mint, freshBook(event.slot, event.creator));
      continue;
    }
    if (event.event !== 'TradeEvent') continue;

    let book = books.get(event.mint);
    if (book === undefined) {
      book = freshBook(event.slot, event.creator);
      books.set(event.mint, book);
    }
    const solAmount = Number(BigInt(event.quote_amount)) / LAMPORTS;
    book.tradeCount += 1;
    book.latestTradeSlot = event.slot;
    if (event.is_buy) {
      book.distinctBuyers.add(event.user);
      book.boughtSol += solAmount;
      book.largestBuySol = Math.max(book.largestBuySol, solAmount);
    } else {
      book.soldSol += solAmount;
      if (event.user === book.creator) book.creatorHasSold = true;
    }
    book.flow.push({
      slot: event.slot,
      signedSol: event.is_buy ? solAmount : -solAmount,
      wasBuy: event.is_buy,
    });

    const price = spotPrice(state, event.mint);
    book.highestPrice = Math.max(book.highestPrice, price);
    const lastSample = book.sampledPrices[book.sampledPrices.length - 1];
    if (lastSample === undefined || event.slot - lastSample.slot >= CFG.priceSampleGapSlots) {
      book.sampledPrices.push({ slot: event.slot, price });
    }
    dropOldTicks(book, event.slot);
  }

  for (const fill of batch.fills) {
    if (fill.side !== 'buy' || fill.status !== 'filled') continue;
    coinsAlreadyBought.add(fill.mint);
    const curve = state.curves.get(fill.mint);
    holdingNotes.set(fill.mint, {
      enteredThroughRelaxedTier: relaxedBuyMints.has(fill.mint),
      filledSlot: batch.slot,
      reserveAtEntrySol: curve === undefined ? 0 : Number(curve.real_quote_reserves) / LAMPORTS,
      bestExitValueSol: 0,
      latestSellAttemptSlot: Number.NEGATIVE_INFINITY,
    });
  }
}

// Price change across the momentum window. The reference is the last sample
// at or before the window start; a coin younger than the window is measured
// from its earliest sample instead.
function momentumOf(book: CoinBook, nowSlot: number, priceNow: number): number | null {
  const referenceSlot = nowSlot - CFG.momentumWindowSlots;
  let reference: PriceTick | undefined;
  for (const sample of book.sampledPrices) {
    if (sample.slot > referenceSlot) break;
    reference = sample;
  }
  reference ??= book.sampledPrices[0];
  if (reference === undefined || reference.price <= 0) return null;
  return priceNow / reference.price - 1;
}

interface FlowSummary {
  netSol: number;
  buyCount: number;
  sellShare: number;
}

function summariseFlow(book: CoinBook): FlowSummary {
  let netSol = 0;
  let buyCount = 0;
  let sellSol = 0;
  let grossSol = 0;
  for (const tick of book.flow) {
    netSol += tick.signedSol;
    grossSol += Math.abs(tick.signedSol);
    if (tick.wasBuy) buyCount += 1;
    else sellSol += -tick.signedSol;
  }
  return { netSol, buyCount, sellShare: grossSol > 0 ? sellSol / grossSol : 0 };
}

// Returns a ranking score when the coin clears every gate for the requested
// tier, or null when any gate rejects it. Higher scores are bought first.
function qualify(state: BotState, mint: string, nowSlot: number, relaxed: boolean): number | null {
  const book = books.get(mint);
  const curve = state.curves.get(mint);
  if (book === undefined || curve === undefined || curve.complete) return null;

  const reserveSol = Number(curve.real_quote_reserves) / LAMPORTS;
  const ageSlots = nowSlot - book.bornSlot;
  const priceNow = spotPrice(state, mint);
  if (priceNow <= 0) return null;

  const reserveFloor = relaxed ? CFG.relaxedReserveFloorSol : CFG.reserveFloorSol;
  const ageCeiling = relaxed ? CFG.relaxedOldestAgeSlots : CFG.oldestAgeSlots;
  if (reserveSol < reserveFloor || reserveSol > CFG.reserveCeilingSol) return null;
  if (ageSlots < CFG.youngestAgeSlots || ageSlots > ageCeiling) return null;
  const freshGap = relaxed ? CFG.relaxedFreshTradeGapSlots : CFG.freshTradeGapSlots;
  if (nowSlot - book.latestTradeSlot > freshGap) return null;

  const tradeFloor = relaxed ? CFG.relaxedTradeFloor : CFG.tradeFloor;
  const buyerFloor = relaxed ? CFG.relaxedBuyerFloor : CFG.buyerFloor;
  if (book.tradeCount < tradeFloor) return null;
  if (book.distinctBuyers.size < buyerFloor) return null;

  const lifetimeVolumeSol = book.boughtSol + book.soldSol;
  const buyShareFloor = relaxed ? CFG.relaxedLifetimeBuyShareFloor : CFG.lifetimeBuyShareFloor;
  if (lifetimeVolumeSol <= 0) return null;
  if (book.boughtSol / lifetimeVolumeSol < buyShareFloor) return null;
  if (book.largestBuySol > CFG.whaleShareCeiling * book.boughtSol) return null;
  if (book.creatorHasSold && !relaxed) return null;
  if (book.highestPrice > 0 && priceNow < book.highestPrice * (1 - CFG.peakPullbackCeiling)) {
    return null;
  }

  const flow = summariseFlow(book);
  const netFloor = relaxed ? CFG.relaxedRecentNetFloorSol : CFG.recentNetFloorSol;
  const recentBuyFloor = relaxed ? CFG.relaxedRecentBuyFloor : CFG.recentBuyFloor;
  if (flow.netSol < netFloor || flow.buyCount < recentBuyFloor) return null;
  // Strict entries also refuse coins already under heavy distribution, even
  // when net flow is still positive.
  if (!relaxed && flow.sellShare > CFG.recentSellShareCeiling) return null;

  const momentum = momentumOf(book, nowSlot, priceNow);
  if (momentum === null) {
    if (!relaxed) return null;
  } else {
    const momentumFloor = relaxed ? CFG.relaxedMomentumFloor : CFG.momentumFloor;
    if (momentum < momentumFloor || momentum > CFG.momentumCeiling) return null;
  }

  // Ranking favours breadth first, then fresh inflow, then a reserve size
  // with room left to grow, with a modest bonus for measured momentum.
  const reserveFit = 1 - Math.min(1, Math.abs(Math.log10(reserveSol / 18)));
  const breadthPoints = Math.min(book.distinctBuyers.size, 60);
  const inflowPoints = Math.min(flow.netSol, 8) * 6;
  const activityPoints = Math.min(flow.buyCount, 40) * 0.8;
  const momentumPoints = momentum === null ? 0 : Math.min(momentum, 0.8) * 10;
  return breadthPoints + inflowPoints + activityPoints + reserveFit * 12 + momentumPoints;
}

function noteFor(mint: string, nowSlot: number): HoldingNote {
  let note = holdingNotes.get(mint);
  if (note === undefined) {
    note = {
      enteredThroughRelaxedTier: false,
      filledSlot: nowSlot,
      reserveAtEntrySol: 0,
      bestExitValueSol: 0,
      latestSellAttemptSlot: Number.NEGATIVE_INFINITY,
    };
    holdingNotes.set(mint, note);
  }
  return note;
}

// Decide whether one holding should be sold in full on this batch.
function exitDue(state: BotState, mint: string, nowSlot: number): boolean {
  const holding = state.positions.get(mint);
  if (holding === undefined) return false;
  const note = noteFor(mint, nowSlot);
  if (nowSlot - note.latestSellAttemptSlot < CFG.sellRetryGapSlots) return false;

  const costSol = Number(holding.cost_lamports) / LAMPORTS;
  const valueSol = liquidationValueSol(state, mint);
  note.bestExitValueSol = Math.max(note.bestExitValueSol, valueSol);

  const curve = state.curves.get(mint);
  const reserveSol = curve === undefined ? 0 : Number(curve.real_quote_reserves) / LAMPORTS;
  const relaxed = note.enteredThroughRelaxedTier;
  const profitTarget = relaxed ? CFG.relaxedProfitTarget : CFG.profitTarget;
  const lossLimit = relaxed ? CFG.relaxedLossLimit : CFG.lossLimit;
  const longestHold = relaxed ? CFG.relaxedLongestHoldSlots : CFG.longestHoldSlots;

  if (costSol > 0 && valueSol >= costSol * profitTarget) return true;
  const trailArmed = costSol > 0 && note.bestExitValueSol >= costSol * CFG.trailArmMultiple;
  if (trailArmed && valueSol <= note.bestExitValueSol * CFG.trailKeepFraction) return true;
  if (costSol > 0 && valueSol <= costSol * lossLimit) return true;
  if (note.reserveAtEntrySol > 0 && reserveSol < note.reserveAtEntrySol * CFG.reserveCollapseFraction) {
    return true;
  }
  if (nowSlot - note.filledSlot >= longestHold) return true;

  const book = books.get(mint);
  const goneQuiet = book !== undefined && nowSlot - book.latestTradeSlot >= CFG.quietSlotsBeforeExit;
  return goneQuiet && costSol > 0 && valueSol < costSol;
}

function handleBatch(state: BotState, batch: Batch): OrderInput[] {
  openingSlot ??= batch.slot;
  absorbBatch(state, batch);
  const nowSlot = batch.slot;
  const orderCap = state.hello.caps.max_orders_per_batch;
  const orders: OrderInput[] = [];

  const mintsWithPendingOrders = new Set<string>();
  for (const pending of state.pending.values()) mintsWithPendingOrders.add(pending.order.mint);

  // Exits are considered before entries: freeing a position slot and banking
  // proceeds matter more than opening another position on the same slot.
  for (const [mint, holding] of state.positions) {
    if (orders.length >= orderCap) break;
    if (mintsWithPendingOrders.has(mint)) continue;
    if (!exitDue(state, mint, nowSlot)) continue;
    noteFor(mint, nowSlot).latestSellAttemptSlot = nowSlot;
    orders.push({
      side: 'sell',
      mint,
      token_amount: holding.token_amount,
      max_slippage_bps: CFG.sellSlippageBps,
    });
    mintsWithPendingOrders.add(mint);
  }

  // Portfolio brakes and the distinct-coin pace decide which entry tiers may
  // run at all on this batch. The final window length is not announced, so
  // pacing assumes roughly nine thousand slots per required distinct coin.
  const equitySol = accountEquitySol(state);
  highestEquitySol = Math.max(highestEquitySol, equitySol);
  const drawdown = highestEquitySol > 0 ? 1 - equitySol / highestEquitySol : 0;
  const elapsedSlots = nowSlot - openingSlot;
  const paceGoal = Math.min(CFG.distinctCoinGoal, Math.floor(elapsedSlots / CFG.paceSlotsPerCoin));
  const relaxedMode =
    elapsedSlots >= CFG.relaxedModeAfterSlots && coinsAlreadyBought.size < paceGoal;
  if (drawdown >= CFG.pauseEntriesDrawdown && !relaxedMode) return orders;

  let freePositionSlots = state.hello.caps.max_open_positions - state.committedPositionCount();
  if (freePositionSlots <= 0 || orders.length >= orderCap) return orders;

  // Ordinary candidates must have traded in this batch, so decisions use
  // fresh information. Relaxed mode may also scan every coin seen so far.
  const candidateMints: string[] = [];
  const queuedCandidates = new Set<string>();
  for (const event of batch.events) {
    if (event.event !== 'TradeEvent' || queuedCandidates.has(event.mint)) continue;
    queuedCandidates.add(event.mint);
    candidateMints.push(event.mint);
  }
  if (relaxedMode) {
    for (const mint of books.keys()) {
      if (!queuedCandidates.has(mint)) candidateMints.push(mint);
    }
  }

  // Strict tier first at full stake. The relaxed tier is consulted only when
  // no strict candidate qualifies, so pacing entries never displace quality.
  let usingRelaxedTier = false;
  let ranked: Array<{ score: number; mint: string }> = [];
  for (const relaxed of relaxedMode ? [false, true] : [false]) {
    ranked = [];
    for (const mint of candidateMints) {
      if (coinsAlreadyBought.has(mint)) continue;
      if (mintsWithPendingOrders.has(mint)) continue;
      if (state.positions.has(mint)) continue;
      const lastAttempt = latestBuyAttempt.get(mint);
      if (lastAttempt !== undefined && nowSlot - lastAttempt < CFG.buyRetryGapSlots) continue;
      const score = qualify(state, mint, nowSlot, relaxed);
      if (score !== null) ranked.push({ score, mint });
    }
    usingRelaxedTier = relaxed;
    if (ranked.length > 0) break;
  }
  ranked.sort((a, b) => b.score - a.score || (a.mint < b.mint ? -1 : 1));

  let spendableSol = Number(state.freeCashLamports()) / LAMPORTS;
  const txFeeSol = Number(state.txFeeLamports()) / LAMPORTS;
  for (const candidate of ranked) {
    if (freePositionSlots <= 0 || orders.length >= orderCap) break;
    const sizeCapSol = Number(state.maxBuyLamports(candidate.mint)) / LAMPORTS;
    let stakeSol = Math.min(CFG.normalStakeSol, sizeCapSol * 0.98);
    if (drawdown >= CFG.halveStakeDrawdown) {
      stakeSol = Math.min(stakeSol, CFG.normalStakeSol / 2);
    }
    // Pacing entries exist to satisfy the distinct-coin guardrail, so their
    // size stays at the minimum that still makes the round trip meaningful.
    if (usingRelaxedTier) stakeSol = Math.min(stakeSol, CFG.relaxedStakeSol);
    const stakeFloor = usingRelaxedTier ? CFG.relaxedStakeFloorSol : CFG.smallestUsefulStakeSol;
    if (stakeSol < stakeFloor) continue;
    if (spendableSol < stakeSol + txFeeSol) continue;

    latestBuyAttempt.set(candidate.mint, nowSlot);
    if (usingRelaxedTier) relaxedBuyMints.add(candidate.mint);
    orders.push({
      side: 'buy',
      mint: candidate.mint,
      quote_lamports: BigInt(Math.floor(stakeSol * LAMPORTS)),
      max_slippage_bps: CFG.buySlippageBps,
    });
    spendableSol -= stakeSol + txFeeSol;
    freePositionSlots -= 1;
    mintsWithPendingOrders.add(candidate.mint);
  }
  return orders;
}

await runBot({ onBatch: handleBatch });
