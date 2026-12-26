// The conversation launcher needs Epic's signalling protocol, no public HTTP or relay.
const fs = require('node:fs')
const path = require('node:path')
const [library, readyPath] = process.argv.slice(2)
const {SignallingServer, InitLogging} = require(library)
// Keep protocol debug dumps out of the terminal. Error logs live only as
// long as the launcher's temporary directory.
InitLogging({logDir:path.dirname(readyPath), logLevelConsole:'warn', logLevelFile:'error'})
const host = '127.0.0.1'
const signal = new SignallingServer({
  streamerPort: 8889, streamerWsOptions: {host},
  playerPort: 8888, playerWsOptions: {
    host, verifyClient: ({origin}) => origin === 'http://127.0.0.1:8764',
  },
  peerOptions: {iceServers: []}, maxSubscribers: 1,
})
signal.streamerRegistry.once('added', () => fs.writeFileSync(readyPath, 'connected'))
process.stdin.on('end', () => process.exit(0))
process.stdin.resume()
