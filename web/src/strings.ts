import { pick } from "./i18n";

const text = (en: string, es: string) => pick({ en, es });
const sides = { one: text("Blue", "Azul"), two: "Coral" };
const wins = (player: keyof typeof sides) => text(`${sides[player]} wins`, `Gana ${sides[player]}`);

export const strings = {
  preparing: text("Preparing the island…", "Preparando la isla…"),
  retry: text("Try again", "Reintentar"),
  loadFailed: text("The board couldn’t load. Check your connection and WebGL support.",
    "No se ha podido cargar el tablero. Comprueba tu conexión y si tu navegador admite WebGL."),
  board: text("Game board", "Tablero de juego"),
  keyboard: text("Santorini board. Arrow keys move the cursor, Enter chooses a tile, Escape goes back.",
    "Tablero de Santorini. Mueve el cursor con las flechas, elige una casilla con Intro y vuelve atrás con Esc."),
  controls: text("Game controls", "Controles de la partida"),
  currentTurn: text("Current turn", "Turno actual"),
  cancel: text("Cancel", "Cancelar"),
  confirm: text("Confirm", "Confirmar"),
  result: text("Result", "Resultado"),
  playAgain: text("Play again", "Jugar otra vez"),
  menu: text("Menu", "Menú"),
  gameMenu: text("Game menu", "Menú de la partida"),
  newGame: text("New game", "Nueva partida"),
  close: text("Close", "Cerrar"),
  done: text("Done", "Listo"),
  objective: text("Step onto level 3 to win.", "Sube al nivel 3 para ganar."),
  domeRule: text("A dome closes a tower to both players.", "La cúpula bloquea la torre para ambos."),

  // Settings and camera controls
  sides,
  playAs: text("Play as", "Tu color"),
  blueFirst: `${sides.one} · ${text("1st", "1.º")}`,
  coralSecond: `${sides.two} · ${text("2nd", "2.º")}`,
  difficulty: text("AI difficulty", "Dificultad"),
  aiDifficulty: text("AI difficulty", "Dificultad de la IA"),
  easy: text("Easy", "Fácil"),
  medium: text("Medium", "Media"),
  hard: text("Hard", "Difícil"),
  extreme: text("Extreme", "Extrema"),
  retryAI: text("Retry AI", "Reintentar"),
  aiStatus: {
    failed: text("Search unavailable · random moves", "IA no disponible · Jugadas al azar"),
    baseline: text("Baseline AI · model unavailable", "IA básica · Modelo no disponible"),
    loading: text("Loading neural AI…", "Cargando la IA neuronal…"),
    model: text("Neural AI ready", "IA neuronal lista"),
  },
  degradedMenu: text("Menu · Neural AI unavailable", "Menú · IA neuronal no disponible"),
  boardView: text("Board view", "Vista del tablero"),
  zoomOut: text("Zoom out", "Alejar"),
  zoomIn: text("Zoom in", "Acercar"),
  resetView: text("Reset view", "Vista inicial"),
  zoomOutTitle: text("Zoom out (−)", "Alejar (−)"),
  zoomInTitle: text("Zoom in (+)", "Acercar (+)"),
  resetViewTitle: text("Reset view (R)", "Restablecer vista (R)"),
  switchTitle: text("Switch sides?", "¿Cambiar de color?"),
  switchWarning: text("Changing sides starts a new game. The current game will end.",
    "Si cambias de color, terminará esta partida y empezará otra."),
  keepPlaying: text("Keep playing", "Seguir jugando"),
  switchSides: text("Switch sides", "Cambiar"),

  // Illustrated guide
  howToPlay: text("How to play", "Cómo jugar"),
  back: text("Back", "Atrás"),
  next: text("Next", "Siguiente"),
  page: (n: number, total: number) => text(`${n} of ${total}`, `${n} de ${total}`),
  placeTitle: text("Place two workers", "Coloca dos trabajadores"),
  placeRule: text("Place one per turn. Blue goes first.", "Uno por turno. Empieza Azul."),
  placeAlt: text("Two blue workers and two coral workers, each on a separate grass tile.",
    "Dos trabajadores azules y dos de color coral, cada uno en una casilla de hierba distinta."),
  moveTitle: text("Move one space", "Muévete una casilla"),
  moveRule: text("Climb up to one level. Drop any distance.", "Puedes subir un nivel o bajar los que quieras."),
  moveAlt: text("The blue target beside the selected worker is one level higher. Diagonal moves count too.",
    "La casilla azul junto al trabajador elegido está un nivel más arriba. También puedes moverte en diagonal."),
  buildTitle: text("Build beside that worker", "Construye al lado"),
  buildRule: text("Add one level on a gold square.", "Añade un nivel en una casilla dorada junto al trabajador que has movido."),
  buildAlt: text("Gold plus signs mark open spaces beside the worker who just moved.",
    "Las cruces doradas indican las casillas libres junto al trabajador que acaba de moverse."),
  domeTitle: text("Block with a dome", "Bloquea con una cúpula"),
  domeGuide: text("Build on level 3 to close it to both players.", "Si construyes sobre el nivel 3, nadie podrá subir a esa torre."),
  domeAlt: text("A blue dome covers the roof of a three-level tower.", "Una cúpula azul cubre una torre de tres niveles."),
  winTitle: text("Step up to level 3 to win", "Sube al nivel 3 para ganar"),
  winRule: text("You also win if your opponent can’t move.", "También ganas si tu rival no puede moverse."),
  winAlt: text("A gold arrow marks the winning move from level 2 to an open level 3.",
    "Una flecha dorada indica la jugada ganadora del nivel 2 a un nivel 3 libre."),

  // Turn, compact strip and tile previews
  yourTurn: text("Your turn", "Tu turno"),
  aiTurn: text("AI turn", "Turno de la IA"),
  loadingAI: text("Loading AI…", "Cargando la IA…"),
  thinking: text("Thinking…", "Pensando…"),
  aiThinking: text("AI thinking…", "La IA piensa…"),
  aiPlacing: text("The AI is placing a worker.", "La IA está colocando un trabajador."),
  aiChoosing: text("The AI is choosing a move and build.", "La IA está eligiendo dónde moverse y construir."),
  place: text("Place", "Coloca"),
  select: text("Select", "Elige"),
  move: text("Move", "Mueve"),
  build: text("Build", "Construye"),
  win: text("Win", "Gana"),
  placeWorker: text("Place a worker", "Coloca un trabajador"),
  firstWorker: text("Choose an open tile for your first worker.", "Elige una casilla libre para tu primer trabajador."),
  secondWorker: text("Choose an open tile for your second worker.", "Elige una casilla libre para tu segundo trabajador."),
  selectWorker: text("Select a worker", "Elige un trabajador"),
  ringedWorker: text("Choose one of your ringed workers.", "Elige uno de los marcados con un aro."),
  moveWorker: text("Move a worker", "Mueve un trabajador"),
  goldArrow: text("Step onto the gold arrow to win.", "Ve a la flecha dorada para ganar."),
  moveNextTo: (at: string) => text(`Choose a blue tile next to ${at}.`, `Elige una casilla azul junto a ${at}.`),
  buildLevel: text("Build a level", "Construye un nivel"),
  buildNextTo: (at: string) => text(`Build next to ${at} on a gold tile.`, `Construye en una casilla dorada junto a ${at}.`),
  dome: text("Dome", "Cúpula"),
  ground: text("Ground", "Suelo"),
  level: (n: number) => text(`Level ${n}`, `Nivel ${n}`),
  buildDome: text("Build a dome", "Coloca una cúpula"),
  buildAtLevel: (n: number) => text(`Build level ${n}`, `Construye el nivel ${n}`),
  winningMove: text("Level 3 · Win", "Nivel 3 · Victoria"),
  worker: text("Worker", "Trabajador"),
  unavailable: text("Unavailable", "No disponible"),

  // Invalid actions also appear in the phone strip.
  occupied: text("That tile is occupied. Choose an open tile.", "Casilla ocupada. Elige otra."),
  blocked: text("A dome blocks this tower.", "Hay una cúpula en esta torre."),
  buildEmpty: text("Choose an empty tile to build on.", "Construye en una casilla libre."),
  stuck: text("This worker has no legal move.", "Ese trabajador no puede moverse."),
  aiTile: text("That tile belongs to the AI.", "Esa casilla es de la IA."),
  buildBeside: text("Build beside the worker you moved.", "Construye junto al trabajador que has movido."),
  selectFirst: text("Choose a ringed worker first.", "Elige primero un trabajador con un aro."),
  tooHigh: text("Climb only one level at a time.", "Solo puedes subir un nivel por turno."),
  moveBeside: text("Move to a neighboring blue tile.", "Ve a una casilla azul contigua."),

  // History
  matchRecord: text("Match record", "Registro de la partida"),
  history: text("Move history", "Historial de jugadas"),
  viewAll: text("View all", "Ver todo"),
  recentFirst: text("Moves, most recent first", "Jugadas, de la más reciente a la más antigua"),
  you: text("You", "Tú"),
  ai: text("AI", "IA"),
  placement: (at: string) => text(`Place ${at}`, `Coloca en ${at}`),
  built: (what: string, at: string) => text(`Built ${what} at ${at}`, `Construcción en ${at} · ${what}`),

  // End of game
  viewBoard: text("View the board", "Ver el tablero"),
  gameOver: text("Game over", "Fin de la partida"),
  draw: text("Draw", "Tablas"),
  victory: text("Victory", "Victoria"),
  defeat: text("Defeat", "Derrota"),
  youWin: text("You win", "Has ganado"),
  aiWins: text("AI wins", "Gana la IA"),
  wins,
  turns: text("Turns", "Turnos"),
  levelsBuilt: text("Levels built", "Niveles"),
  domes: text("Domes", "Cúpulas"),
  resultLine: (player: keyof typeof sides, n: number) =>
    `${wins(player)} · ${n} ${n === 1 ? text("turn", "turno") : text("turns", "turnos")}`,
  neitherCanMove: text("Neither side can move.", "Nadie puede moverse."),
  reachedLevel: (at: string) => text(`Level 3 reached at ${at}.`, `Nivel 3 alcanzado en ${at}.`),
  youClimbed: (at: string) => text(`You reached level 3 at ${at}.`, `Has subido al nivel 3 en ${at}.`),
  aiClimbed: (at: string) => text(`The AI reached level 3 at ${at}.`, `La IA ha subido al nivel 3 en ${at}.`),
  aiStuck: text("The AI has no legal move left.", "La IA se ha quedado sin movimientos."),
  youStuck: text("Your workers have no legal move left.", "Tus trabajadores ya no pueden moverse."),
  noAIMove: text("The AI has no legal move.", "La IA no puede moverse."),
  noMove: text("You have no legal move.", "No puedes moverte."),

  // Replay export, titles and highlight captions
  exportReplay: text("Export replay", "Exportar repetición"),
  directing: text("Directing the replay…", "Preparando la repetición…"),
  renderingOpening: text("Rendering the opening…", "Creando la introducción…"),
  renderingHighlight: (n: number, total: number) =>
    text(`Rendering highlight ${n} of ${total}…`, `Creando escena ${n} de ${total}…`),
  renderingResult: text("Rendering the result…", "Creando el final…"),
  finishing: text("Finishing the video…", "Terminando el vídeo…"),
  replayReady: text("Replay ready", "Repetición lista"),
  shareVideo: text("Save or share video", "Guardar o compartir el vídeo"),
  canceled: text("Export canceled", "Exportación cancelada"),
  exportFailed: text("Couldn’t export the replay. Try again.", "No se ha podido exportar la repetición. Inténtalo de nuevo."),
  moveNumber: (n: number) => text(`Move ${n}`, `Jugada ${n}`),
  moveCount: (n: number) => text(`${n} ${n === 1 ? "move" : "moves"}`, `${n} ${n === 1 ? "jugada" : "jugadas"}`),
  reaches: (at: string) => text(`reaches level 3 at ${at}`, `alcanza el nivel 3 en ${at}`),
  traps: text("leaves no legal move", "deja al rival sin movimientos"),
  blocks: (at: string) => text(`blocks the climb at ${at}`, `bloquea la subida en ${at}`),
  caps: (at: string) => text(`caps ${at} with a dome`, `coloca una cúpula en ${at}`),
  oneReply: text("leaves just one reply", "deja una sola respuesta"),
  climbs: (n: number, at: string) => text(`climbs to level ${n} at ${at}`, `sube al nivel ${n} en ${at}`),
  raises: (at: string) => text(`raises ${at} to level 3`, `eleva ${at} al nivel 3`),
  movesAndBuilds: (to: string, at: string) => text(`moves to ${to} and builds at ${at}`, `va a ${to} y construye en ${at}`),

  showcase: text("SANTORINI WORKERS", "TRABAJADORES DE SANTORINI"),
  roles: text("BUILDER · ARCHITECT \u00a0 | \u00a0 PLAYER ONE · PLAYER TWO", "OBRERO · ARQUITECTA \u00a0 | \u00a0 JUGADOR 1 · JUGADOR 2"),
  builder: (n: number) => text(`P${n} BUILDER`, `J${n} OBRERO`),
  architect: (n: number) => text(`P${n} ARCHITECT`, `J${n} ARQUITECTA`),
};

// Bind only text nodes and the three translatable attributes. Keeping icons
// outside the marked spans preserves them when setting textContent.
export function translateDocument(): void {
  for (const attr of ["", "aria-label", "title", "alt"]) {
    const marker = attr ? `data-i18n-${attr}` : "data-i18n";
    for (const element of document.querySelectorAll(`[${marker}]`)) {
      const key = element.getAttribute(marker) as keyof typeof strings;
      const value = strings[key];
      if (typeof value !== "string") throw new Error(`Unknown translation: ${key}`);
      if (attr) element.setAttribute(attr, value);
      else element.textContent = value;
    }
  }
}
