import os
import discord
import asyncio
import logging
from dotenv import load_dotenv
from threading import Thread
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables from parent directory
dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
load_dotenv(dotenv_path)

# Get Discord token and channel ID from environment variables
DISCORD_TOKEN = os.getenv('DISCORD_TOKEN')
DISCORD_CHANNEL_ID = os.getenv('DISCORD_CHANNEL_ID')

if not DISCORD_TOKEN or not DISCORD_CHANNEL_ID:
    logger.error("Discord token or channel ID not found in .env file")

# Initialize Discord client with required intents
intents = discord.Intents.default()
client = discord.Client(intents=intents)

# Store sent signals to track and update them
# Format: {signal_id: {message_id, channel_id, symbol, predicted_direction, timestamp}}
sent_signals = {}

@client.event
async def on_ready():
    """Log when the bot is ready"""
    logger.info(f'Discord bot logged in as {client.user}')

async def send_signal(symbol, direction, confidence, probabilities, timestamp):
    """Send trading signal to Discord channel"""
    if not client.is_ready():
        logger.error("Discord client is not ready. Signal not sent.")
        return False, None
    
    try:
        channel = client.get_channel(int(DISCORD_CHANNEL_ID))
        if not channel:
            logger.error(f"Could not find channel with ID {DISCORD_CHANNEL_ID}")
            return False, None
        
        # Choose color based on prediction direction
        if "bullish" in direction:
            color = 0x00ff00  # Green for bullish
        elif "bearish" in direction:
            color = 0xff0000  # Red for bearish
        else:
            color = 0xffff00  # Yellow for horizontal
        
        # Create an embedded message for better formatting
        embed = discord.Embed(
            title=f"Trading Signal: {symbol}",
            description=f"Prediction for next candle",
            color=color
        )
        
        embed.add_field(name="Direction", value=direction, inline=False)
        embed.add_field(name="Confidence", value=f"{confidence:.2f}", inline=True)
        embed.add_field(name="Timestamp", value=timestamp, inline=True)
        embed.add_field(
            name="Probabilities", 
            value=f"Horizontal: {probabilities[0]:.2f}\nUp: {probabilities[1]:.2f}\nDown: {probabilities[2]:.2f}",
            inline=False
        )
        embed.set_footer(text=f"Signal ID: {timestamp} (Awaiting Result)")
        
        # Send the message
        message = await channel.send(embed=embed)
        
        # Store the signal details for later update
        signal_id = timestamp
        sent_signals[signal_id] = {
            'message_id': message.id,
            'channel_id': channel.id,
            'symbol': symbol,
            'predicted_direction': direction,
            'confidence': confidence,
            'timestamp': timestamp
        }
        
        logger.info(f"Signal for {symbol} sent to Discord channel {DISCORD_CHANNEL_ID} with ID {signal_id}")
        return True, signal_id
        
    except Exception as e:
        logger.error(f"Error sending signal to Discord: {str(e)}")
        return False, None

async def update_signal_result(signal_id, actual_direction, result):
    """Update a previously sent signal with the actual result"""
    if not client.is_ready():
        logger.error("Discord client is not ready. Signal not updated.")
        return False
    
    if signal_id not in sent_signals:
        logger.error(f"Signal ID {signal_id} not found in sent signals.")
        return False
    
    try:
        # Get the stored signal info
        signal_info = sent_signals[signal_id]
        channel = client.get_channel(signal_info['channel_id'])
        
        if not channel:
            logger.error(f"Could not find channel with ID {signal_info['channel_id']}")
            return False
        
        # Get the original message
        try:
            message = await channel.fetch_message(signal_info['message_id'])
        except discord.NotFound:
            logger.error(f"Message {signal_info['message_id']} not found in channel {signal_info['channel_id']}")
            return False
        
        # Get the original embed
        if len(message.embeds) == 0:
            logger.error(f"No embeds found in message {signal_info['message_id']}")
            return False
        
        embed = message.embeds[0]
        
        # Determine color and result text
        result_color = embed.color
        if result == "WIN":
            result_text = "✅ WIN"
            result_color = 0x00ff00  # Green
        elif result == "LOSS":
            result_text = "❌ LOSS"
            result_color = 0xff0000  # Red
        else:
            result_text = "⚠️ NEUTRAL"
            result_color = 0xffff00  # Yellow
        
        # Create a new embed with updated information
        new_embed = discord.Embed(
            title=f"{embed.title} - {result_text}",
            description=embed.description,
            color=result_color
        )
        
        # Transfer existing fields
        for field in embed.fields:
            new_embed.add_field(name=field.name, value=field.value, inline=field.inline)
        
        # Add result information
        new_embed.add_field(
            name="Result", 
            value=f"Predicted: {signal_info['predicted_direction']}\nActual: {actual_direction}\nOutcome: {result_text}", 
            inline=False
        )
        
        new_embed.set_footer(text=f"Signal ID: {signal_id} (Completed)")
        
        # Edit the message with updated embed
        await message.edit(embed=new_embed)
        logger.info(f"Updated signal {signal_id} with result {result}")
        
        # Keep the signal in the dictionary but mark it as completed
        signal_info['completed'] = True
        signal_info['result'] = result
        signal_info['actual_direction'] = actual_direction
        
        return True
        
    except Exception as e:
        logger.error(f"Error updating signal result: {str(e)}")
        return False

def start_discord_bot():
    """Start the Discord bot in a non-blocking way"""
    def run_bot():
        asyncio.run(client.start(DISCORD_TOKEN))
    
    # Start bot in a separate thread so it doesn't block the main program
    bot_thread = Thread(target=run_bot)
    bot_thread.daemon = True  # Thread will exit when the main program exits
    bot_thread.start()
    logger.info("Discord bot thread started")
    return bot_thread

def send_discord_signal(symbol, direction, confidence, probabilities, timestamp):
    """Send a signal to Discord (wrapper for async function)"""
    # Create a new event loop for this thread if needed
    try:
        future = asyncio.run_coroutine_threadsafe(
            send_signal(symbol, direction, confidence, probabilities, timestamp),
            client.loop
        )
        
        # Wait for the result with a timeout
        return future.result(timeout=10)
    except Exception as e:
        logger.error(f"Error in send_discord_signal: {str(e)}")
        return False, None

def update_discord_signal_result(signal_id, actual_direction, result):
    """Update a signal with its result (wrapper for async function)"""
    try:
        future = asyncio.run_coroutine_threadsafe(
            update_signal_result(signal_id, actual_direction, result),
            client.loop
        )
        
        # Wait for the result with a timeout
        return future.result(timeout=10)
    except Exception as e:
        logger.error(f"Error in update_discord_signal_result: {str(e)}")
        return False
