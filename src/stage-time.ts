export function stagePosition(times: number[], hour: number): number {
  if (times.length < 2 || hour < times[0]) return 0;
  const next = times.findIndex(time => time > hour);
  if (next < 0) return times.length - 1;
  return next - 1 + (hour - times[next - 1]) / (times[next] - times[next - 1]);
}
